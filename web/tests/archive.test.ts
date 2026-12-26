import assert from 'node:assert/strict';
import {
	chmod,
	mkdir,
	open,
	readdir,
	readFile,
	stat,
	symlink,
	truncate,
	writeFile,
	type FileHandle
} from 'node:fs/promises';
import { once, type EventEmitter } from 'node:events';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import { DetectionArchive, ArchivePathError } from '../src/lib/server/archive.ts';
import { archiveMedia } from '../src/lib/server/file-media.ts';
import { detectionKey, mergeDetections } from '../src/lib/detections.ts';
import { recordingMetadata, temporaryDirectory } from './support/files.ts';

const timestamp = '2026-09-22T10-00-00.000000';
const location = { category: 'cow', stage: 'approved', timestamp, resource: 'video.mp4' };
const metadata = recordingMetadata(timestamp);

test('manual review overrides filtering, survives restart and can restore the original validator result', async (t) => {
	const { root, event, archive } = await fixture(t);
	const address = { type: 'cow', archiveStage: 'approved' as const, timestamp };
	const original = await readFile(path.join(event, 'metadata.json'), 'utf8');
	const before = (await archive.page({ offset: 0, limit: 24 })).items[0];
	const rejected = await archive.review(address, false, 'web');
	assert.equal(rejected.stage, 'rejected');
	assert.equal(rejected.validated, true, 'The original AI verdict is preserved');
	assert.equal(rejected.review?.source, 'web');
	// The review lives in the recording's one metadata file, beside the AI verdict.
	const saved = JSON.parse(await readFile(path.join(event, 'metadata.json'), 'utf8'));
	assert.deepEqual(
		{ ...saved, review: { ...saved.review, reviewed_at: '' } },
		{ ...metadata, review: { validated: false, source: 'web', reviewed_at: '' } }
	);
	assert.deepEqual((await readdir(event)).sort(), ['metadata.json', 'video.mp4']);
	assert.equal(detectionKey(rejected), detectionKey(before));
	assert.equal((await archive.locations({ stage: 'approved' })).length, 0);
	assert.equal((await archive.locations({ stage: 'rejected' })).length, 1);
	const restarted = new DetectionArchive(root);
	assert.equal((await restarted.page({ offset: 0, limit: 24 })).items[0].stage, 'rejected');
	const restored = await restarted.review(address, null, 'web');
	assert.equal(restored.stage, 'approved');
	assert.equal(restored.review, null);
	assert.equal(await readFile(path.join(event, 'metadata.json'), 'utf8'), original);
	assert.equal(await readFile(path.join(event, 'video.mp4'), 'utf8'), '0123456789');
});

test('all destinations of one event share a manual review; concurrent edits finish consistently', async (t) => {
	const { root, event, archive } = await fixture(t);
	const event_id = 'a'.repeat(32);
	await writeFile(path.join(event, 'metadata.json'), JSON.stringify({ ...metadata, event_id }));
	const copy = path.join(root, 'second category', 'unvalidated', timestamp);
	await mkdir(copy, { recursive: true });
	await writeFile(path.join(copy, 'metadata.json'), JSON.stringify({ ...metadata, event_id }));
	assert.equal(await archive.reviewEvent('b'.repeat(32), true, 'telegram'), false);
	await Promise.all([
		archive.reviewEvent(event_id, true, 'telegram'),
		archive.review({ type: 'cow', archiveStage: 'approved', timestamp }, false, 'web')
	]);
	const { items } = await archive.page({ offset: 0, limit: 24 });
	assert.equal(items.length, 2);
	assert.ok(items.every((item) => item.stage === 'rejected' && item.review?.source === 'web'));
});

test('reviewing refuses traversal and missing recordings without creating archive folders', async (t) => {
	const { archive } = await fixture(t);
	await assert.rejects(
		archive.review({ type: '..', archiveStage: 'approved', timestamp }, true, 'web'),
		ArchivePathError
	);
	await assert.rejects(
		archive.review({ type: 'missing', archiveStage: 'approved', timestamp }, true, 'web'),
		{ code: 'ENOENT' }
	);
	assert.deepEqual(await archive.types(), ['cow']);
});

test('deleting a recording removes its files and it from the list, and nothing outside the archive', async (t) => {
	const { archive, event } = await fixture(t);
	const address = { type: 'cow', archiveStage: 'approved' as const, timestamp };
	assert.equal((await archive.page({ offset: 0, limit: 24 })).items.length, 1);
	await assert.rejects(archive.remove({ ...address, type: '..' }), ArchivePathError);
	await archive.remove(address);
	await assert.rejects(readFile(path.join(event, 'metadata.json')), { code: 'ENOENT' });
	assert.equal((await archive.page({ offset: 0, limit: 24 })).items.length, 0);
	await assert.rejects(archive.remove(address), { code: 'ENOENT' });
});

test('an unreadable review excludes that recording with a warning instead of losing the decision', async (t) => {
	const { archive, event } = await fixture(t);
	const address = { type: 'cow', archiveStage: 'approved' as const, timestamp };
	const damaged = JSON.stringify({ ...metadata, review: { validated: 'false' } });
	await writeFile(path.join(event, 'metadata.json'), damaged);
	const page = await archive.page({ offset: 0, limit: 24 });
	assert.equal(page.items.length, 0);
	assert.equal(page.warnings, 1);
	await assert.rejects(archive.readReview(address));
	// Reviewing again must not silently replace what could not be understood.
	await assert.rejects(archive.review(address, true, 'web'));
	assert.equal(await readFile(path.join(event, 'metadata.json'), 'utf8'), damaged);
});

test(
	'a review keeps the permissions the detector gave the metadata file',
	{ skip: process.platform === 'win32' },
	async (t) => {
		const { archive, event } = await fixture(t);
		const file = path.join(event, 'metadata.json');
		await chmod(file, 0o644);
		await archive.review({ type: 'cow', archiveStage: 'approved', timestamp }, true, 'web');
		assert.equal((await stat(file)).mode & 0o777, 0o644);
	}
);

async function fixture(t: TestContext) {
	const directory = await temporaryDirectory(t, 'ai-archive-');
	const root = path.join(directory, 'detections');
	const event = path.join(root, location.category, location.stage, timestamp);
	await mkdir(event, { recursive: true });
	await writeFile(path.join(event, 'metadata.json'), JSON.stringify(metadata));
	await writeFile(path.join(event, 'video.mp4'), '0123456789');
	return { directory, root, event, archive: new DetectionArchive(root) };
}

async function watchArchiveFiles(t: TestContext, file: string): Promise<FileHandle[]> {
	const probe = await open(file);
	const prototype: FileHandle = Object.getPrototypeOf(probe);
	await probe.close();
	const handles: FileHandle[] = [];
	const stat = prototype.stat;
	t.mock.method(prototype, 'stat', function (this: FileHandle) {
		handles.push(this);
		return stat.call(this);
	});
	return handles;
}

test('archive filters, stable pagination and identity include category and stage', async (t) => {
	const { root, archive } = await fixture(t);
	for (const [category, stage] of [
		['sheep', 'approved'],
		['cow', 'rejected']
	]) {
		const folder = path.join(root, category, stage, timestamp);
		await mkdir(folder, { recursive: true });
		await writeFile(path.join(folder, 'metadata.json'), JSON.stringify(metadata));
	}
	await mkdir(path.join(root, 'cow', '.pending', 'event-in-progress'), { recursive: true });
	assert.deepEqual(await archive.types(), ['cow', 'sheep']);
	const first = await archive.page({ offset: 0, limit: 2 });
	const second = await archive.page({ offset: first.nextOffset, limit: 2 });
	assert.equal(first.hasMore, true);
	assert.equal(second.hasMore, false);
	assert.equal(new Set([...first.items, ...second.items].map(detectionKey)).size, 3);
	assert.deepEqual(
		first.items.map((entry) => entry.stage),
		['approved', 'rejected']
	);
	assert.equal(
		(await archive.page({ type: 'sheep', stage: 'rejected', offset: 0, limit: 10 })).items.length,
		0
	);
});

test('a damaged recording leaves other recordings readable and reports a warning; repairs are picked up', async (t) => {
	const { root, event, archive } = await fixture(t);
	assert.deepEqual(await new DetectionArchive(path.join(root, 'missing')).types(), []);
	await writeFile(path.join(event, 'metadata.json'), '{broken');
	const other = path.join(root, 'cow', 'approved', '2026-09-21T10-00-00.000000');
	await mkdir(other, { recursive: true });
	await writeFile(path.join(other, 'metadata.json'), JSON.stringify(metadata));
	const first = await archive.page({ offset: 0, limit: 24 });
	assert.equal(first.items.length, 1);
	assert.equal(first.warnings, 1);
	assert.equal(first.nextOffset, 2);
	await writeFile(
		path.join(event, 'metadata.json'),
		JSON.stringify({ ...metadata, duration: 'invalid' })
	);
	assert.equal((await archive.page({ offset: 0, limit: 24 })).warnings, 1);
	await writeFile(path.join(event, 'metadata.json'), JSON.stringify(metadata));
	const repaired = await archive.page({ offset: 0, limit: 24 });
	assert.equal(repaired.items.length, 2);
	assert.equal(repaired.warnings, 0);
});

test('a page is filled past any number of damaged recordings', async (t) => {
	const { root, archive } = await fixture(t);
	for (let minute = 10; minute < 50; minute++) {
		const damaged = path.join(root, 'cow', 'approved', `2026-09-23T10-${minute}-00.000000`);
		await mkdir(damaged, { recursive: true });
		await writeFile(path.join(damaged, 'metadata.json'), '{broken');
	}
	const page = await archive.page({ offset: 0, limit: 4 });
	assert.deepEqual(
		page.items.map((item) => item.timestamp),
		[timestamp]
	);
	assert.equal(page.warnings, 40);
	assert.equal(page.hasMore, false);
});

test('publishing a new recording between offset pages does not duplicate displayed detections', async (t) => {
	const { root, archive } = await fixture(t);
	async function record(timestamp: string) {
		const event = path.join(root, 'cow', 'approved', timestamp);
		await mkdir(event, { recursive: true });
		await writeFile(path.join(event, 'metadata.json'), JSON.stringify({ ...metadata, timestamp }));
	}
	const older = ['2026-09-22T09-00-00.000000', '2026-09-22T08-00-00.000000'];
	for (const timestamp of older) await record(timestamp);
	const first = await archive.page({ offset: 0, limit: 2 });
	await record('2026-09-22T11-00-00.000000');
	const second = await archive.page({ offset: first.nextOffset, limit: 2 });
	assert.equal(detectionKey(first.items[1]), detectionKey(second.items[0]));
	const displayed = mergeDetections(first.items, second.items);
	assert.deepEqual(
		displayed.map((entry) => entry.timestamp),
		[timestamp, ...older]
	);
	assert.deepEqual(mergeDetections(displayed, second.items), displayed);
	assert.equal(second.nextOffset, 4);
	assert.equal(second.hasMore, false);
});

test('an already aborted archive request closes its file without creating a broken stream', async (t) => {
	const { root, event } = await fixture(t);
	const files = await watchArchiveFiles(t, path.join(event, 'video.mp4'));
	const reason = new Error('Client disconnected');
	await assert.rejects(
		archiveMedia(
			root,
			location,
			new Request('http://localhost', { signal: AbortSignal.abort(reason) })
		),
		reason
	);
	assert.equal(files.length, 1);
	assert.equal(files[0].fd, -1);
});

for (const cancellation of ['request', 'response'] as const) {
	test(
		`${cancellation} cancellation closes an archive file before the download finishes`,
		{ timeout: 2000 },
		async (t) => {
			const { root, event } = await fixture(t);
			const video = path.join(event, 'video.mp4');
			await truncate(video, 64 * 1024 * 1024);
			const files = await watchArchiveFiles(t, video);
			const abort = new AbortController();
			const response = await archiveMedia(
				root,
				location,
				new Request('http://localhost', { signal: abort.signal })
			);
			assert.equal(files.length, 1);
			// FileHandle is an EventEmitter at runtime; Node 22 typings omit that inheritance.
			const closed = once(files[0] as FileHandle & EventEmitter, 'close');
			if (cancellation === 'request') {
				abort.abort();
				await assert.rejects(response.arrayBuffer(), { name: 'AbortError' });
			} else {
				await response.body!.cancel();
			}
			await closed;
			assert.equal(files[0].fd, -1);
		}
	);
}

test('decoded traversal cannot read outside the archive', async (t) => {
	const { root, archive } = await fixture(t);
	for (const type of ['..', '../secrets', '..\\secrets', '/tmp', 'cow\0']) {
		await assert.rejects(archive.page({ type, offset: 0, limit: 1 }), ArchivePathError);
		const response = await archiveMedia(
			root,
			{ ...location, category: type },
			new Request('http://localhost')
		);
		assert.equal(response.status, 404);
	}
});

test('symbolic links cannot read outside the archive', async (t) => {
	const { directory, root } = await fixture(t);
	await writeFile(path.join(directory, 'secret.json'), '{"secret":true}');
	try {
		await symlink(
			path.join(directory, 'secret.json'),
			path.join(root, 'cow', 'approved', timestamp, 'escape.json'),
			'file'
		);
	} catch (error) {
		if (process.platform === 'win32' && (error as NodeJS.ErrnoException).code === 'EPERM') {
			t.skip('Windows requires Developer Mode or elevated permission to create symbolic links.');
			return;
		}
		throw error;
	}
	assert.equal(
		(
			await archiveMedia(
				root,
				{ ...location, resource: 'escape.json' },
				new Request('http://localhost')
			)
		).status,
		404
	);
});

for (const [range, status, body, contentRange] of [
	[null, 200, '0123456789', null],
	['bytes=2-5', 206, '2345', 'bytes 2-5/10'],
	['bytes=7-', 206, '789', 'bytes 7-9/10'],
	['bytes=-3', 206, '789', 'bytes 7-9/10'],
	['bytes=-99', 206, '0123456789', 'bytes 0-9/10'],
	['bytes=0-0', 206, '0', 'bytes 0-0/10'],
	['bytes=7-99', 206, '789', 'bytes 7-9/10'],
	['bytes=10-', 416, '', 'bytes */10'],
	['bytes=5-2', 416, '', 'bytes */10'],
	['bytes=-0', 416, '', 'bytes */10'],
	['bytes=0-1,4-5', 200, '0123456789', null],
	['items=10-', 200, '0123456789', null],
	['bytes=word-3', 200, '0123456789', null],
	['bytes=-', 200, '0123456789', null],
	['invalid', 200, '0123456789', null]
] as const) {
	test(`archive media serves ${range ?? 'a full file'} with status ${status}`, async (t) => {
		const { root } = await fixture(t);
		const response = await archiveMedia(
			root,
			location,
			new Request('http://localhost', { headers: range ? { Range: range } : {} })
		);
		assert.equal(response.status, status);
		assert.equal(response.headers.get('content-range'), contentRange);
		assert.equal(await response.text(), body);
		if (status !== 416) {
			assert.equal(response.headers.get('content-length'), String(body.length));
			assert.equal(response.headers.get('content-type'), 'video/mp4');
		}
	});
}

test('empty media has no satisfiable byte range', async (t) => {
	const { root, event } = await fixture(t);
	await truncate(path.join(event, 'video.mp4'), 0);
	const full = await archiveMedia(root, location, new Request('http://localhost'));
	assert.equal(full.status, 200);
	assert.equal(full.headers.get('content-length'), '0');
	assert.equal(await full.text(), '');
	const partial = await archiveMedia(
		root,
		location,
		new Request('http://localhost', { headers: { Range: 'bytes=0-' } })
	);
	assert.equal(partial.status, 416);
	assert.equal(partial.headers.get('content-range'), 'bytes */0');
});

test('HEAD and conditional ranges do not claim an unsupported partial representation', async (t) => {
	const { root } = await fixture(t);
	const head = await archiveMedia(
		root,
		location,
		new Request('http://localhost', { method: 'HEAD', headers: { Range: 'bytes=2-3' } })
	);
	assert.equal(head.status, 200);
	assert.equal(head.headers.get('content-length'), '10');
	assert.equal(await head.text(), '');
	const conditional = await archiveMedia(
		root,
		location,
		new Request('http://localhost', { headers: { Range: 'bytes=2-3', 'If-Range': 'outdated' } })
	);
	assert.equal(conditional.status, 200);
	assert.equal(await conditional.text(), '0123456789');
});

test('missing media and unsupported resources return 404', async (t) => {
	const { root } = await fixture(t);
	for (const resource of ['absent.jpg', 'injected.svg', '../config.json', '..\\config.json']) {
		assert.equal(
			(await archiveMedia(root, { ...location, resource }, new Request('http://localhost'))).status,
			404
		);
	}
});

test('filtering by individual honors live name overrides, ignores candidates, paginates, and survives review updates', async (t) => {
	const { root, archive } = await fixture(t);
	const event_id = 'e'.repeat(32);
	async function writeRecording(
		ts: string,
		individuals: {
			track: number;
			label: string;
			sighting: string;
			name: string | null;
			candidates: { name: string; score: number }[];
		}[],
		extra: Record<string, unknown> = {}
	) {
		const folder = path.join(root, 'cow', 'approved', ts);
		await mkdir(folder, { recursive: true });
		await writeFile(
			path.join(folder, 'metadata.json'),
			JSON.stringify({ ...metadata, timestamp: ts, individuals, ...extra })
		);
	}
	const sRecorded = '1'.repeat(32);
	const sRenamed = '2'.repeat(32);
	const sNamedLater = '3'.repeat(32);
	const sCandidate = '4'.repeat(32);
	const sDeleted = '5'.repeat(32);
	await writeRecording(
		'2026-09-22T12-00-00.000000',
		[{ track: 1, label: 'cow', sighting: sRecorded, name: 'Bella', candidates: [] }],
		{ event_id }
	);
	await writeRecording('2026-09-22T11-00-00.000000', [
		{ track: 2, label: 'cow', sighting: sRenamed, name: 'Bella', candidates: [] }
	]);
	await writeRecording('2026-09-22T10-30-00.000000', [
		{ track: 3, label: 'cow', sighting: sNamedLater, name: null, candidates: [] }
	]);
	await writeRecording('2026-09-22T09-30-00.000000', [
		{ track: 4, label: 'cow', sighting: sDeleted, name: 'Bella', candidates: [] }
	]);
	await writeRecording('2026-09-22T09-00-00.000000', [
		{
			track: 5,
			label: 'cow',
			sighting: sCandidate,
			name: null,
			candidates: [{ name: 'Bella', score: 0.42 }]
		}
	]);
	const overrides: Record<string, string | null> = {
		[sRenamed]: 'Clara',
		[sNamedLater]: 'Bella',
		[sDeleted]: null
	};
	const nameOf = ({ sighting }: { sighting: string }) =>
		Object.hasOwn(overrides, sighting) ? overrides[sighting] : undefined;
	const first = await archive.page({ individual: 'Bella', offset: 0, limit: 1 }, nameOf);
	const second = await archive.page(
		{ individual: 'Bella', offset: first.nextOffset, limit: 2 },
		nameOf
	);
	assert.equal(first.hasMore, true);
	assert.equal(second.hasMore, false);
	assert.deepEqual(
		[...first.items, ...second.items].map((item) => item.timestamp),
		['2026-09-22T12-00-00.000000', '2026-09-22T10-30-00.000000']
	);
	assert.deepEqual(
		(await archive.locations({ individual: 'Clara' }, nameOf)).map((item) => item.timestamp),
		['2026-09-22T11-00-00.000000']
	);
	// A recording of when there was one kind is of cows, and a goat can have the same name.
	const kinds = async (kind: string) =>
		(await archive.locations({ individual: 'Bella', kind }, nameOf)).length;
	assert.deepEqual([await kinds('cow'), await kinds('goat')], [2, 0]);
	// Updating a review via saveReview must keep cached individuals intact.
	assert.equal(await archive.reviewEvent(event_id, false, 'telegram'), true);
	assert.deepEqual(
		(await archive.locations({ stage: 'rejected', individual: 'Bella' }, nameOf)).map(
			(item) => item.timestamp
		),
		['2026-09-22T12-00-00.000000']
	);
});
