import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, stat, symlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';
import { DetectionArchive } from '../src/lib/server/archive.ts';
import {
	clearModelCache,
	diskSpace,
	folderSize,
	recordingCleanup,
	removeRecordings
} from '../src/lib/server/storage.ts';
import { cowIndividuals, readerRules } from './support/configuration.ts';
import { temporaryDirectory } from './support/files.ts';

test('recording cleanup requires an unchanged preview and preserves recent and unfinished events', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-cleanup-');
	const archive = new DetectionArchive(directory);
	const old = 'activity/approved/2026-01-01T12-00-00';
	const recent = 'activity/rejected/2026-02-01T12-00-00';
	const pending = 'activity/.pending/2026-01-01T13-00-00';
	for (const item of [old, recent, pending]) {
		await mkdir(path.join(directory, item), { recursive: true });
		await writeFile(path.join(directory, item, 'image.jpg'), 'recording');
	}
	// Cleanup must still include damaged recordings, which the gallery cannot display.
	await writeFile(path.join(directory, old, 'metadata.json'), '{broken');
	const preview = await recordingCleanup(archive, '2026-02-01');
	assert.equal(preview.count, 1);
	const another = 'activity/rejected/2026-01-02T12-00-00';
	await mkdir(path.join(directory, another), { recursive: true });
	await assert.rejects(
		removeRecordings(archive, '2026-02-01', preview.revision),
		/recordings changed/
	);
	assert.equal(await readFile(path.join(directory, old, 'image.jpg'), 'utf8'), 'recording');
	const reviewed = await recordingCleanup(archive, '2026-02-01');
	assert.equal(await removeRecordings(archive, '2026-02-01', reviewed.revision), 2);
	for (const item of [old, another])
		await assert.rejects(readdir(path.join(directory, item)), { code: 'ENOENT' });
	for (const item of [recent, pending])
		assert.equal(await readFile(path.join(directory, item, 'image.jpg'), 'utf8'), 'recording');
});

test('model cleanup removes prepared and unused downloads while keeping referenced detector and identity originals', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-model-cleanup-');
	const hash = (value: string) => createHash('sha256').update(value).digest('hex').slice(0, 16);
	const detUrl = 'https://models.example.test/detection.pt';
	const reidUrl = 'https://models.example.test/reid.onnx';
	const likenessUrl = 'https://models.example.test/likeness.onnx';
	const finderUrl = 'https://models.example.test/finder.onnx';
	const linesUrl = 'https://models.example.test/lines.onnx';
	const readerUrl = 'https://models.example.test/reader.onnx';
	const keptHashes = [detUrl, reidUrl, likenessUrl, finderUrl, linesUrl, readerUrl].map(hash);
	const unused = 'b'.repeat(16);
	for (const folder of [...keptHashes, unused, 'prepared', 'custom']) {
		await mkdir(path.join(directory, 'models', folder), { recursive: true });
		await writeFile(path.join(directory, 'models', folder, 'model.onnx'), 'weights');
	}
	await writeFile(path.join(directory, 'models', 'yolo.pt'), 'weights');
	const base = cowIndividuals({
		model: reidUrl,
		providers: {
			readers: {
				'ear-tag': {
					finder: finderUrl,
					lines: linesUrl,
					reader: readerUrl,
					...readerRules
				}
			}
		}
	});
	await clearModelCache(directory, {
		detectors: [{ detection: { source: ['0'] }, yolo: { model: detUrl } }],
		individuals: { ...base, pictures: { ...base.pictures, model: likenessUrl } }
	});
	assert.deepEqual(
		(await readdir(path.join(directory, 'models'))).sort(),
		[...keptHashes, 'custom', 'yolo.pt'].sort()
	);
});

test('checking free space before the first recording leaves the recordings folder absent', async (t) => {
	const recordings = path.join(await temporaryDirectory(t, 'ai-storage-'), 'detections');
	assert.ok((await diskSpace(recordings)).total > 0);
	// Importing an earlier installation refuses to replace an existing recordings folder.
	await assert.rejects(stat(recordings), { code: 'ENOENT' });
});

test('folderSize returns null when absent, sums nested regular files, and skips symlinks', async (t) => {
	const root = await temporaryDirectory(t, 'ai-folder-size-');
	const target = path.join(root, 'individuals');
	assert.equal(await folderSize(target), null);
	await mkdir(path.join(target, 'sightings', 'a'.repeat(32)), { recursive: true });
	await writeFile(path.join(target, 'names.json'), '12345');
	await writeFile(path.join(target, 'sightings', 'a'.repeat(32), 'crop-1.jpg'), '1234567890');
	assert.equal(await folderSize(target), 15);
	const outside = path.join(root, 'outside');
	await mkdir(outside, { recursive: true });
	await writeFile(path.join(outside, 'large.bin'), 'x'.repeat(100));
	try {
		await symlink(path.join(outside, 'large.bin'), path.join(target, 'file-link.bin'), 'file');
		await symlink(outside, path.join(target, 'dir-link'), 'dir');
	} catch (error) {
		if (process.platform === 'win32' && (error as NodeJS.ErrnoException).code === 'EPERM') {
			return;
		}
		throw error;
	}
	assert.equal(await folderSize(target), 15);
});
