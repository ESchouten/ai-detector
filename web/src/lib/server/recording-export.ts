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

function dinoNotice(): string {
	return 'For DINO recordings, dino-filtered means blocked locally and dino-passed means sent to the next step. Only human reviews determine approved or rejected. Check unreviewed examples before training.';
}

// A later manual correction must keep the original filter decision visible for training.
function exportFolder({ type, stage, review, dinoFiltered, timestamp }: ArchiveLocation): string {
	if (dinoFiltered === undefined) return path.posix.join('detections', type, stage, timestamp);
	const outcome = dinoFiltered ? 'dino-filtered' : 'dino-passed';
	const label = review ? (review.validated ? 'approved' : 'rejected') : 'unreviewed';
	return path.posix.join('detections', type, outcome, label, timestamp);
}

function includeFile(name: string, photosOnly: boolean): boolean {
	if (photosOnly) return PHOTO_FILES.has(name);
	return name === 'metadata.json' || path.extname(name).toLowerCase() in MEDIA_TYPES;
}

// A review can change while the ZIP streams. Use the same metadata for the folder,
// evaluation and file, even if an earlier archive listing still has the old review.
async function* recording(
	directory: string,
	location: ArchiveLocation,
	photosOnly: boolean,
	collision: boolean,
	evaluation: DinoEvaluation
): AsyncGenerator<ZipEntry> {
	const { type, archiveStage, timestamp } = location;
	const folder = await archivePath(directory, type, archiveStage, timestamp);
	const entries = (await readdir(folder, { withFileTypes: true })).filter(
		(item) => item.isFile() && includeFile(item.name, photosOnly)
	);
	let content: string | undefined;
	if (location.dinoFiltered !== undefined) {
		if (entries.some((item) => item.name === 'metadata.json'))
			content = await readFile(await archivePath(folder, 'metadata.json'), 'utf8');
		const metadata = dinoExportMetadata(content);
		evaluation.record(metadata);
		location = {
			...location,
			review: metadata?.review ?? null,
			dinoFiltered: metadata?.dino?.filtered ?? location.dinoFiltered
		};
	}
	const name = exportFolder(location);
	const target = collision ? name + '-' + archiveStage : name;
	for (const entry of entries) {
		const name = path.posix.join(target, entry.name);
		if (entry.name === 'metadata.json' && content !== undefined) yield { name, content };
		else
			yield { name, file: await archivePath(directory, type, archiveStage, timestamp, entry.name) };
	}
}

async function* recordingFiles(
	directory: string,
	locations: ArchiveLocation[],
	photosOnly: boolean
): AsyncGenerator<ZipEntry> {
	if (photosOnly) yield { name: 'PHOTOS-ONLY.txt', content: photosNotice() };
	yield {
		name: 'README.txt',
		content:
			`AI Detector recordings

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
` + (locations.some((item) => item.dinoFiltered !== undefined) ? '\n' + dinoNotice() + '\n' : '')
	};
	const evaluation = new DinoEvaluation();
	// Two stages can contain the same timestamp and end up with the same human label.
	const key = (item: ArchiveLocation) =>
		item.dinoFiltered === undefined
			? exportFolder(item)
			: path.posix.join(item.type, item.timestamp);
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
