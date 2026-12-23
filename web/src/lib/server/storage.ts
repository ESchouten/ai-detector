import { createHash } from 'node:crypto';
import { lstat, readdir, rm, statfs } from 'node:fs/promises';
import path from 'node:path';
import type { Config } from '../schema.ts';
import { archivePath, type DetectionArchive } from './archive.ts';
import { identityModels } from './configuration/published-presets.ts';
import { isMissingFile } from './json-file.ts';

/** Free space where recordings go; before the first one, the folder they will be made in. */
export async function diskSpace(directory: string) {
	// Checking must not create the folder: importing an earlier installation needs it absent.
	const { bsize, bavail, blocks } = await statfs(directory).catch((error) => {
		if (isMissingFile(error)) return statfs(path.dirname(directory));
		throw error;
	});
	const available = bsize * bavail;
	const total = bsize * blocks;
	return { available, total, low: available < Math.max(2 * 1024 ** 3, total * 0.05) };
}

/** Total size in bytes of regular files under `directory`, skipping symbolic links, or null if absent. */
export async function folderSize(directory: string): Promise<number | null> {
	let entries;
	try {
		entries = await readdir(directory, { withFileTypes: true });
	} catch (error) {
		if (isMissingFile(error)) return null;
		throw error;
	}
	let total = 0;
	const stack = entries.map((entry) => ({ entry, full: path.join(directory, entry.name) }));
	while (stack.length) {
		const current = stack.pop()!;
		if (current.entry.isSymbolicLink()) continue;
		try {
			if (current.entry.isDirectory()) {
				const children = await readdir(current.full, { withFileTypes: true });
				for (const child of children)
					stack.push({ entry: child, full: path.join(current.full, child.name) });
			} else if (current.entry.isFile()) {
				const info = await lstat(current.full);
				if (info.isFile()) total += info.size;
			}
		} catch (error) {
			if (isMissingFile(error)) continue;
			throw error;
		}
	}
	return total;
}

export async function recordingCleanup(archive: DetectionArchive, before: string) {
	const locations = (await archive.addresses()).filter(
		(item) => item.timestamp.slice(0, 10) < before
	);
	const revision = createHash('sha256')
		.update(
			JSON.stringify(
				locations.map(({ type, archiveStage, timestamp }) => [type, archiveStage, timestamp])
			)
		)
		.digest('hex');
	return { locations, revision, count: locations.length };
}

/** Only remove the completed events the user just reviewed; active .pending events are excluded. */
export async function removeRecordings(
	archive: DetectionArchive,
	before: string,
	revision: string
): Promise<number> {
	const preview = await recordingCleanup(archive, before);
	if (preview.revision !== revision)
		throw new Error('The recordings changed. Check the number of recordings and confirm again.');
	let removed = 0;
	try {
		for (const location of preview.locations) {
			const folder = await archivePath(
				archive.directory,
				location.type,
				location.archiveStage,
				location.timestamp
			);
			await rm(folder, { recursive: true });
			removed++;
		}
	} finally {
		archive.invalidate();
	}
	return removed;
}

/** Called only while monitoring is paused. Originals referenced by settings are preserved. */
export async function clearModelCache(directory: string, config: Config): Promise<void> {
	const models = path.join(directory, 'models');
	const referenced = [
		...Object.values(config.detectors)
			.flatMap((detector) => [detector.yolo?.model, detector.dino?.model])
			.filter((model): model is string => typeof model === 'string' && model.length > 0),
		...Object.values(config.individuals).flatMap(identityModels)
	];
	const retained = new Set(
		referenced.flatMap((model) => {
			const relative = path.relative(models, path.resolve(directory, model));
			return [
				createHash('sha256').update(model).digest('hex').slice(0, 16),
				relative.split(path.sep)[0]
			];
		})
	);
	let entries;
	try {
		entries = await readdir(models, { withFileTypes: true });
	} catch (error) {
		if (isMissingFile(error)) return;
		throw error;
	}
	for (const entry of entries) {
		if (entry.isSymbolicLink() || retained.has(entry.name)) continue;
		if (entry.isDirectory() && (entry.name === 'prepared' || /^[a-f0-9]{16}$/.test(entry.name)))
			await rm(path.join(models, entry.name), { recursive: true });
	}
}
