import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import type { LiveFrame } from '../src/lib/generated/contract.js';
import { liveRecord, LiveRecords, LiveStream, type LiveRecord } from '../src/lib/live-stream.ts';

const jpeg = (text: string) => new TextEncoder().encode(text);

function found(camera: string, detector = 'detector-1', boxes: LiveFrame['boxes'] = []): LiveFrame {
	const image = { width: 960, height: 540 };
	return { type: 'frame', camera, detector, valid_for: 15, image, boxes };
}

test('records survive being cut anywhere on the way', () => {
	const records: LiveRecord[] = [
		{ camera: 'barn', picture: jpeg('first picture') },
		{ camera: 'calving-pen', picture: jpeg('') },
		{ camera: 'barn', frame: found('barn') },
		{ camera: 'barn', frame: null },
		{ camera: 'barn', picture: jpeg('second') }
	];
	const sent = Buffer.concat(records.map(liveRecord));
	for (let cut = 1; cut < sent.length; cut++) {
		const received = new LiveRecords();
		assert.deepEqual(
			[...received.read(sent.subarray(0, cut)), ...received.read(sent.subarray(cut))],
			records,
			`cut at ${cut}`
		);
	}
});

/** A page, what it asked the server for, and a way to answer each request. */
function page(t: TestContext) {
	const requests: {
		query: string;
		signal: AbortSignal;
		send(record: LiveRecord): Promise<void>;
		end(): Promise<void>;
	}[] = [];
	const live = new LiveStream(
		async (query, signal) =>
			new ReadableStream<Uint8Array>({
				start(controller) {
					signal.addEventListener('abort', () => controller.error(new Error('aborted')));
					requests.push({
						query,
						signal,
						async send(record) {
							controller.enqueue(liveRecord(record));
							await settled();
						},
						async end() {
							controller.close();
							await settled();
						}
					});
				}
			})
	);
	const pictures = (camera: string) => {
		const seen: (string | null)[] = [];
		const leave = live.onPicture(camera, (picture) => seen.push(picture));
		t.after(leave);
		return { seen, leave };
	};
	const frames = (camera: string) => {
		const seen: { now: LiveFrame[] } = { now: [] };
		const leave = live.onFrames(camera, (value) => (seen.now = value));
		t.after(leave);
		return { seen, leave };
	};
	return { requests, pictures, frames };
}

/** What was sent has been read by the page. */
const settled = () => new Promise<void>((resolve) => setImmediate(resolve));

test('a page uses one connection for all it shows and asks again when that changes', async (t) => {
	const { requests, pictures, frames } = page(t);
	const barn = pictures('barn');
	const pen = pictures('pen');
	const boxes = frames('pen');
	await settled();
	assert.deepEqual(
		requests.map(({ query }) => query),
		['picture=barn&picture=pen&frames=pen']
	);
	await requests[0].send({ camera: 'barn', picture: jpeg('barn 1') });
	await requests[0].send({ camera: 'barn', picture: jpeg('barn 2') });
	await requests[0].send({ camera: 'pen', frame: found('pen') });
	assert.equal(barn.seen.length, 2);
	assert.equal(await (await fetch(barn.seen[1]!)).text(), 'barn 2');
	// The picture that was replaced is released again.
	await assert.rejects(fetch(barn.seen[0]!));
	assert.deepEqual(pen.seen, []);

	const again = pictures('barn');
	assert.deepEqual(again.seen, [barn.seen[1]]);
	barn.leave();
	await settled();
	assert.equal(requests.length, 1);
	again.leave();
	await settled();
	assert.equal(requests[0].signal.aborted, true);
	assert.equal(requests[1].query, 'picture=pen&frames=pen');
	// What stays is not told that anything ended.
	assert.deepEqual(pen.seen, []);
	assert.equal(boxes.seen.now.length, 1);
	pen.leave();
	boxes.leave();
	await settled();
	assert.equal(requests[1].signal.aborted, true);
	assert.equal(requests.length, 2);
});

test('a camera without more pictures shows them again when they return or someone tries again', async (t) => {
	const { requests, pictures } = page(t);
	const first = pictures('barn');
	await settled();
	await requests[0].send({ camera: 'barn', picture: jpeg('') });
	await requests[0].send({ camera: 'barn', picture: jpeg('back') });
	assert.equal(first.seen[0], null);
	assert.equal(await (await fetch(first.seen[1]!)).text(), 'back');
	await requests[0].send({ camera: 'barn', picture: jpeg('') });
	assert.equal(requests.length, 1);
	first.leave();
	pictures('barn');
	await settled();
	assert.equal(requests.length, 2);
});

test('each camera keeps what its own detectors find, until they find nothing or are gone', async (t) => {
	const { requests, frames } = page(t);
	const shed = frames('shed').seen;
	const pen = frames('pen').seen;
	await settled();
	const [{ send }] = requests;
	const boxes = [
		{
			...{ x1: 10, y1: 20, x2: 300, y2: 400 },
			label: 'mounting',
			confidence: 0.93,
			track_id: 7,
			outline: [],
			identity: null
		}
	];
	await send({ camera: 'shed', frame: found('shed', 'detector-1', boxes) });
	await send({ camera: 'shed', frame: found('shed', 'detector-2') });
	await send({ camera: 'pen', frame: found('pen') });
	assert.deepEqual(
		shed.now.map((frame) => frame.detector),
		['detector-1', 'detector-2']
	);
	assert.deepEqual(shed.now[0].boxes, boxes);
	await send({ camera: 'shed', frame: found('shed') });
	assert.deepEqual(shed.now[0].boxes, []);
	await send({ camera: 'shed', frame: null });
	assert.deepEqual(shed.now, []);
	assert.equal(pen.now.length, 1);
});

test('boxes do not stay on moving pictures when nothing newer comes', async (t) => {
	t.mock.timers.enable({ apis: ['setTimeout'] });
	const { requests, frames } = page(t);
	const shed = frames('shed').seen;
	await settled();
	await requests[0].send({ camera: 'shed', frame: found('shed') });
	t.mock.timers.tick(14_000);
	await requests[0].send({ camera: 'shed', frame: found('shed', 'detector-2') });
	await requests[0].send({ camera: 'shed', frame: found('shed') });
	t.mock.timers.tick(14_000);
	assert.equal(shed.now.length, 2);
	t.mock.timers.tick(1_000);
	assert.deepEqual(shed.now, []);
});

test('a page that lost its connection shows nothing old and connects again by itself', async (t) => {
	t.mock.timers.enable({ apis: ['setTimeout'] });
	const { requests, pictures, frames } = page(t);
	const barn = pictures('barn');
	const boxes = frames('barn').seen;
	await settled();
	await requests[0].send({ camera: 'barn', picture: jpeg('barn') });
	await requests[0].send({ camera: 'barn', frame: found('barn') });
	await requests[0].end();
	assert.equal(barn.seen.at(-1), null);
	assert.deepEqual(boxes.now, []);
	assert.equal(requests.length, 1);
	t.mock.timers.tick(5_000);
	await settled();
	assert.equal(requests[1].query, requests[0].query);
	await requests[1].end();
	barn.leave();
	await settled();
	assert.equal(requests[2].query, 'frames=barn');
});
