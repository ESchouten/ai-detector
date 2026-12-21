import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import type { RecordingExportFilter } from '../detections.ts';
import { DinoEvaluation } from './dino-evaluation.ts';
import {
	archivePath,
	dinoExportMetadata,
	type ArchiveLocation,
	type DetectionArchive,
	type IndividualNameLookup
} from './archive.ts';
import { MEDIA_TYPES } from './file-media.ts';
import { zipDownload, type ZipEntry } from './zip-download.ts';

const PHOTO_FILES = new Set(['clean.jpg', 'metadata.json']);

function photosNotice(): string {
	return 'This export holds the original photos only: pictures with boxes and video clips were left out.\n';
}

function includeFile(name: string, photosOnly: boolean): boolean {
	if (photosOnly) return PHOTO_FILES.has(name);
	return name === 'metadata.json' || path.extname(name).toLowerCase() in MEDIA_TYPES;
}

// The evaluation counts the metadata the ZIP holds, even if a review changed since the listing.
async function* recording(
	directory: string,
	location: ArchiveLocation,
	photosOnly: boolean,
	collision: boolean,
	evaluation: DinoEvaluation
): AsyncGenerator<ZipEntry> {
	const { type, stage, archiveStage, timestamp } = location;
	const folder = await archivePath(directory, type, archiveStage, timestamp);
	// Older archives can have the same timestamp in different stages. Reviewing must not overwrite either in the ZIP.
	const target = path.posix.join(
		'detections',
		type,
		stage,
		collision ? `${timestamp}-${archiveStage}` : timestamp
	);
	let content: string | undefined;
	for (const entry of await readdir(folder, { withFileTypes: true })) {
		if (!entry.isFile() || !includeFile(entry.name, photosOnly)) continue;
		const name = path.posix.join(target, entry.name);
		const file = await archivePath(folder, entry.name);
		if (entry.name === 'metadata.json' && location.dinoFiltered !== undefined) {
			content = await readFile(file, 'utf8');
			yield { name, content };
		} else yield { name, file };
	}
	if (location.dinoFiltered !== undefined) evaluation.record(dinoExportMetadata(content));
}

async function* recordingFiles(
	directory: string,
	locations: ArchiveLocation[],
	photosOnly: boolean
): AsyncGenerator<ZipEntry> {
	if (photosOnly) yield { name: 'PHOTOS-ONLY.txt', content: photosNotice() };
	yield {
		name: 'README.txt',
		content: `AI Detector recordings

${locations.length} recorded events.

Files are grouped by category, stage and recording timestamp under detections/.
clean.jpg is the original image when available; best.jpg includes annotations.
Other saved images, video clips and metadata.json are included unchanged.
Manual reviews override the original stage. In metadata.json, review records the
manual decision and its origin; validated remains the validator's original result.
Dates follow the recording dates shown in AI Detector.

An accepted event is not a verified bounding-box annotation. Review and annotate
the original images or video frames before using them to train a model.

This export does not include application settings or camera login details.
`
	};
	const evaluation = new DinoEvaluation();
	const key = ({ type, stage, timestamp }: ArchiveLocation) =>
		path.posix.join(type, stage, timestamp);
	const names = new Map<string, number>();
	for (const item of locations) names.set(key(item), (names.get(key(item)) ?? 0) + 1);
	for (const item of locations) {
		yield* recording(directory, item, photosOnly, names.get(key(item))! > 1, evaluation);
	}
	const report = evaluation.report();
	if (report.recordings) {
		yield { name: 'dino-evaluation.json', content: JSON.stringify(report, null, 2) + '\n' };
	}
}

export async function exportRecordings(
	archive: DetectionArchive,
	filter: RecordingExportFilter,
	request: Request,
	nameOf?: IndividualNameLookup
): Promise<Response> {
	const { content, ...selection } = filter;
	const locations = await archive.locations(selection, nameOf);
	if (!locations.length) return new Response('No recordings match these filters.', { status: 404 });
	return zipDownload(
		`AI-Detector-recordings-${new Date().toISOString().slice(0, 10)}.zip`,
		recordingFiles(archive.directory, locations, content === 'photos'),
		request
	);
}
