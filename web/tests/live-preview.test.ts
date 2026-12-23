import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import writeFileAtomic from 'write-file-atomic';
import {
	detectionBoxLabel,
	identityLabel,
	isIndividual,
	nameOnLeft,
	pictureFit
} from '../src/lib/live-preview.ts';
import {
	createCameraOverlayStream,
	createLivePictureStream,
	previewTargets
} from '../src/lib/server/live-preview.ts';
import { detectorOn, settings } from './support/configuration.ts';
import { waitFor } from './support/timers.ts';

const config = settings({
	cameras: { shed: { source: 'rtsp://user:secret@camera/live' }, pen: { source: '0' } },
	detectors: {
		'detector-1': detectorOn(['shed', 'pen'], { name: 'People', detection: { interval: 1 } }),
		'detector-2': detectorOn(['shed'], { name: 'Vehicles', detection: { interval: 1 } })
	}
});
const box = {
	x1: 1,
	y1: 2,
	x2: 10,
	y2: 12,
	label: 'cow',
	confidence: 0.9,
	track_id: 17,
	outline: [],
	identity: null
};

/** Windows refuses to replace a file the stream is reading at that moment; the
 * detector's next picture would replace it instead. */
async function replace(file: string, data: string) {
	for (let attempt = 1; ; attempt++) {
		try {
			return await writeFileAtomic(file, data);
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code !== 'EPERM' || attempt === 10) throw error;
			await delay(20);
		}
	}
}

async function fixture(t: TestContext) {
	const directory = await mkdtemp(path.join(tmpdir(), 'detector-live-'));
	await mkdir(path.join(directory, 'frames'));
	const readers: ReadableStreamDefaultReader<Uint8Array>[] = [];
	t.after(async () => {
		for (const reader of readers) await reader.cancel();
		// A stream that closed by itself may still be removing its lease; Windows refuses
		// a second removal of that file until the first has finished.
		await rm(directory, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
	});
	const session = async (run_id = 'run-1', updated_at = new Date().toISOString()) => {
		await replace(
			path.join(directory, 'session.json'),
			JSON.stringify({ version: 1, run_id, updated_at })
		);
	};
	const frame = async (detector: string, changes = {}, camera = 'shed') => {
		await replace(
			path.join(directory, 'frames', `${camera}.${detector}.json`),
			JSON.stringify({
				version: 1,
				run_id: 'run-1',
				camera,
				detector,
				published_at: new Date().toISOString(),
				image: { width: 24, height: 16 },
				boxes: [box],
				...changes
			})
		);
	};
	const open = (cameras = ['shed']) => {
		const abort = new AbortController();
		const targets = previewTargets(config, cameras);
		const stream = createCameraOverlayStream(directory, targets, abort.signal);
		const reader = stream.getReader();
		readers.push(reader);
		return { reader, abort };
	};
	const lease = path.join(directory, 'leases', 'shed.json');
	return { directory, session, frame, open, lease };
}

/** The event that clears the boxes of one detector on the camera `shed`. */
function status(detector: string): string {
	return `event: status\ndata: {"camera":"shed","detector":"${detector}"}\n\n`;
}

async function chunk(reader: ReadableStreamDefaultReader<Uint8Array>): Promise<string> {
	const result = await reader.read();
	assert.equal(result.done, false, 'Preview closed unexpectedly');
	return new TextDecoder().decode(result.value);
}

async function nextUpdate(reader: ReadableStreamDefaultReader<Uint8Array>): Promise<string> {
	// A poll already in flight can queue a heartbeat before a fixture changes.
	let output: string;
	do {
		output = await chunk(reader);
	} while (output.startsWith('event: heartbeat\n'));
	return output;
}

async function closed(reader: ReadableStreamDefaultReader<Uint8Array>): Promise<void> {
	while (true) {
		const result = await reader.read();
		if (result.done) return;
		assert.match(new TextDecoder().decode(result.value), /^event: heartbeat\n/);
	}
}

test(
	'multiple viewers share their lease and reader cancellation cleans the last lease',
	{ timeout: 10000 },
	async (t) => {
		const { open, lease } = await fixture(t);
		const first = open();
		const second = open();
		assert.equal(await chunk(first.reader), status('detector-1') + status('detector-2'));
		await chunk(second.reader);
		await waitFor(
			async () => JSON.parse(await readFile(lease, 'utf8').catch(() => '{}')).version === 1
		);
		await first.reader.cancel();
		assert.equal(JSON.parse(await readFile(lease, 'utf8')).version, 1);
		await second.reader.cancel();
		await assert.rejects(readFile(lease), { code: 'ENOENT' });
	}
);

test(
	'an aborted HTTP request removes its lease and a simultaneous new viewer retains one',
	{ timeout: 10000 },
	async (t) => {
		const { open, lease } = await fixture(t);
		const first = open();
		await chunk(first.reader);
		first.abort.abort();
		const replacement = open();
		await chunk(replacement.reader);
		await waitFor(
			async () =>
				JSON.parse(await readFile(lease, 'utf8').catch(() => '{}')).expires_at > Date.now() / 1000
		);
		await closed(first.reader);
		await replacement.reader.cancel();
		await assert.rejects(readFile(lease), { code: 'ENOENT' });
	}
);

test(
	'a formerly fresh frame expires independently per detector; unchanged streams send a heartbeat',
	{ timeout: 5000 },
	async (t) => {
		const { session, frame, open } = await fixture(t);
		await session();
		await frame('detector-1');
		await frame('detector-2');
		const { reader } = open();
		assert.match(await chunk(reader), /event: frame/);
		assert.match(await chunk(reader), /event: heartbeat/);
		await frame('detector-1', { published_at: new Date(Date.now() - 16000).toISOString() });
		assert.equal(await nextUpdate(reader), status('detector-1'));
	}
);

test(
	'a stopped detector clears its formerly fresh pictures and a different run closes for a configuration reload',
	{ timeout: 5000 },
	async (t) => {
		const { directory, session, frame, open } = await fixture(t);
		await session();
		await frame('detector-1');
		const { reader } = open();
		assert.match(await chunk(reader), /event: frame/);
		await rm(path.join(directory, 'session.json'));
		assert.equal(await nextUpdate(reader), status('detector-1'));
		await session('run-2');
		await closed(reader);
	}
);

test(
	'old-run and malformed records are never shown as current results',
	{ timeout: 5000 },
	async (t) => {
		const { directory, session, frame, open } = await fixture(t);
		await session();
		await frame('detector-1', { run_id: 'previous-run' });
		await frame('detector-2', { image: null });
		const { reader } = open();
		assert.equal(await chunk(reader), status('detector-1') + status('detector-2'));
		await reader.cancel();
		assert.equal((await readdir(path.join(directory, 'leases'))).length, 0);
	}
);

test('tracked boxes carry who they are to the camera picture', { timeout: 5000 }, async (t) => {
	const { session, frame, open } = await fixture(t);
	await session();
	const identity = { sighting: 'a'.repeat(32), name: '412', candidates: [] };
	await frame('detector-1', { boxes: [{ ...box, identity }] });
	await frame('detector-2', { boxes: [{ ...box, identity: { ...identity, sighting: '..' } }] });
	const { reader } = open();
	const output = await chunk(reader);
	assert.ok(output.includes(`"identity":${JSON.stringify(identity)}`));
	assert.ok(output.endsWith(status('detector-2')));
});

test('a box shows the name it is recognised by, and every name it resembles when unsure', () => {
	const identity = {
		sighting: 'a'.repeat(32),
		name: null,
		candidates: [
			{ name: '412', score: 0.4 },
			{ name: '233', score: 0.1 }
		]
	};
	assert.equal(detectionBoxLabel(box), 'cow · 90% · #17');
	assert.equal(detectionBoxLabel({ ...box, identity }), '412 / 233? · #17');
	assert.equal(detectionBoxLabel({ ...box, identity: { ...identity, name: '412' } }), '412 · #17');
	assert.equal(
		detectionBoxLabel({ ...box, identity: { ...identity, candidates: [] } }),
		'cow · 90% · #17'
	);
	assert.equal(identityLabel(null), null);
	assert.equal(identityLabel({ ...identity, candidates: [] }), null);
});

test('a box the detector follows to tell who it is, is an individual', () => {
	const unnamed = { sighting: 'a'.repeat(32), name: null, candidates: [] };
	const outline: [number, number][] = [
		[3, 2],
		[10, 7],
		[3, 12]
	];
	assert.equal(isIndividual(box), false);
	assert.equal(isIndividual({ ...box, outline }), true);
	assert.equal(isIndividual({ ...box, identity: unnamed }), true);
});

test('a name stands left of its individual unless only the right has room', () => {
	assert.equal(nameOnLeft(box, 40, 1), true);
	assert.equal(nameOnLeft(box, 40, 5), false);
	// Too wide for either side.
	assert.equal(nameOnLeft(box, 40, 31), true);
});

test('a picture is fitted in the middle of an overlay of another shape', () => {
	assert.deepEqual(pictureFit({ width: 40, height: 20 }, 80, 80), { scale: 2, left: 0, top: 20 });
	assert.deepEqual(pictureFit({ width: 40, height: 20 }, 80, 20), { scale: 1, left: 20, top: 0 });
});

test(
	'a slow reader skips intermediate pictures and receives the newest available record',
	{ timeout: 5000 },
	async (t) => {
		const { session, frame, open } = await fixture(t);
		await session();
		await frame('detector-1');
		const { reader } = open();
		await delay(700);
		await frame('detector-1', { boxes: [{ ...box, label: 'intermediate' }] });
		await delay(700);
		await frame('detector-1', { boxes: [{ ...box, label: 'newest' }] });
		assert.ok(!(await chunk(reader)).includes('intermediate'));
		assert.match(await nextUpdate(reader), /newest/);
	}
);

test(
	'a stale process heartbeat suppresses even recently published pictures',
	{ timeout: 5000 },
	async (t) => {
		const { session, frame, open } = await fixture(t);
		await session('run-1', new Date(Date.now() - 7000).toISOString());
		await frame('detector-1');
		const { reader } = open();
		assert.equal(await chunk(reader), status('detector-1') + status('detector-2'));
	}
);

test(
	'camera overlays multiplex cameras and detectors, and a stale frame clears only its own camera',
	{ timeout: 10000 },
	async (t) => {
		const { directory, session, frame, open } = await fixture(t);
		await session();
		await frame('detector-1');
		await frame('detector-2');
		await frame('detector-1', { boxes: [] }, 'pen');
		const { reader, abort } = open(['shed', 'pen']);
		const output = await chunk(reader);
		const frames = output
			.split('\n')
			.filter((line) => line.startsWith('data: '))
			.map((line) => JSON.parse(line.slice(6)));
		assert.deepEqual(
			frames.map(({ camera, detector, name }) => [camera, detector, name]),
			[
				['shed', 'detector-1', 'People'],
				['pen', 'detector-1', 'People'],
				['shed', 'detector-2', 'Vehicles']
			]
		);
		assert.deepEqual(frames[0].image, { width: 24, height: 16 });
		assert.deepEqual(frames[0].boxes, [box]);
		assert.deepEqual(frames[1].boxes, []);
		assert.ok(!output.includes('secret'));
		await waitFor(async () => (await readdir(path.join(directory, 'leases'))).length === 2);
		await frame('detector-1', { published_at: new Date(Date.now() - 16000).toISOString() });
		const stale = await nextUpdate(reader);
		assert.match(stale, /event: status/);
		assert.match(stale, /"camera":"shed"/);
		assert.ok(!stale.includes('"camera":"pen"'));
		abort.abort();
		await closed(reader);
		await waitFor(async () => (await readdir(path.join(directory, 'leases'))).length === 0);
	}
);

/** A camera's own preview: pictures numbered from 100, until it is stopped. */
function ownConnection() {
	const opened: AbortSignal[] = [];
	const open = (signal: AbortSignal) => {
		opened.push(signal);
		let next = 100;
		return new ReadableStream<Uint8Array>({
			async pull(controller) {
				await delay(20);
				if (signal.aborted) controller.close();
				else controller.enqueue(Uint8Array.of(next++));
			}
		});
	};
	return { open, opened };
}

test(
	'a camera the running detector reads shows its pictures, without a connection of its own',
	{ timeout: 10000 },
	async (t) => {
		const { directory, lease } = await fixture(t);
		const camera = ownConnection();
		await replace(
			path.join(directory, 'session.json'),
			JSON.stringify({
				version: 1,
				run_id: 'run-1',
				updated_at: new Date().toISOString(),
				pictures: ['shed']
			})
		);
		await mkdir(path.join(directory, 'pictures'));
		const abort = new AbortController();
		const reader = createLivePictureStream(
			directory,
			'shed',
			camera.open,
			abort.signal
		).getReader();
		await waitFor(async () =>
			(await readFile(lease, 'utf8').catch(() => '')).includes('expires_at')
		);
		await replace(path.join(directory, 'pictures', 'shed.jpg'), 'first');
		assert.equal(new TextDecoder().decode((await reader.read()).value), 'first');
		await delay(20);
		await replace(path.join(directory, 'pictures', 'shed.jpg'), 'second');
		assert.equal(new TextDecoder().decode((await reader.read()).value), 'second');
		assert.equal(camera.opened.length, 0);
		await reader.cancel();
		await assert.rejects(readFile(lease), { code: 'ENOENT' });
	}
);

test(
	'a camera the detector does not read, or a detector that stopped, uses its own connection until the detector shows it',
	{ timeout: 10000 },
	async (t) => {
		const { directory } = await fixture(t);
		const camera = ownConnection();
		const session = (pictures: string[]) =>
			replace(
				path.join(directory, 'session.json'),
				JSON.stringify({
					version: 1,
					run_id: 'run-1',
					updated_at: new Date().toISOString(),
					pictures
				})
			);
		await session(['pen']);
		await mkdir(path.join(directory, 'pictures'));
		const reader = createLivePictureStream(
			directory,
			'shed',
			camera.open,
			new AbortController().signal
		).getReader();
		t.after(() => reader.cancel());
		assert.equal((await reader.read()).value?.[0], 100);
		assert.equal(camera.opened.length, 1);
		await session(['shed']);
		await replace(path.join(directory, 'pictures', 'shed.jpg'), 'detector');
		await waitFor(async () => {
			const { value } = await reader.read();
			return new TextDecoder().decode(value) === 'detector';
		});
		assert.equal(camera.opened[0].aborted, true);
	}
);
