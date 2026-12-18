import { readdir } from 'node:fs/promises';
import path from 'node:path';
import type { RecordingExportFilter } from '../detections.ts';
import {
	archivePath,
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
	const names = new Map<string, number>();
	for (const location of locations) {
		const name = exportFolder(location);
		names.set(name, (names.get(name) ?? 0) + 1);
	}
	for (const location of locations) {
		const { type, archiveStage, timestamp } = location;
		const folder = await archivePath(directory, type, archiveStage, timestamp);
		// Reviews can bring equal timestamps in different archive stages into one ZIP folder.
		const name = exportFolder(location);
		const target = names.get(name)! > 1 ? name + '-' + archiveStage : name;
		const entries = await readdir(folder, { withFileTypes: true });
		for (const entry of entries) {
			if (!entry.isFile() || (photosOnly && !PHOTO_FILES.has(entry.name))) continue;
			if (
				entry.name !== 'metadata.json' &&
				!(path.extname(entry.name).toLowerCase() in MEDIA_TYPES)
			)
				continue;
			yield {
				name: path.posix.join(target, entry.name),
				file: await archivePath(directory, type, archiveStage, timestamp, entry.name)
			};
		}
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
