import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import type { LiveFrame, Watch } from '../src/lib/generated/contract.ts';
import { LiveRecords, type LiveRecord } from '../src/lib/live-stream.ts';
import { createLiveStream, LiveView, TAKEN } from '../src/lib/server/live-view.ts';

const text = (bytes: Uint8Array) => new TextDecoder().decode(bytes);
const found = (camera: string, label = 'cow', detector = 'detector-1'): LiveFrame => ({
	type: 'frame',
	camera,
	detector,
	valid_for: 15,
	image: { width: 24, height: 16 },
	boxes: [
		{
			...{ x1: 1, y1: 2, x2: 10, y2: 12 },
			label,
			confidence: 0.9,
			track_id: 17,
			outline: [],
			identity: null
		}
	]
});

/** A running detector that reads the camera `shed`, and what it is asked to show. */
function running(view: LiveView, cameras = ['shed']) {
	const asked: Watch[] = [];
	view.begin((command) => asked.push(command));
	view.take({ type: 'cameras', cameras });
	const picture = (camera: string, jpeg: string) =>
		view.take({ type: 'picture', camera, jpeg: btoa(jpeg) });
	return { asked, picture };
}

/** Connections of their own to cameras, each giving what it is told to. */
function connections() {
	const opened: { source: string; signal: AbortSignal; give(picture: string): void }[] = [];
	const connect = (source: string, signal: AbortSignal) =>
		new ReadableStream<Uint8Array>({
			start(controller) {
				const give = (picture: string) => controller.enqueue(new TextEncoder().encode(picture));
				opened.push({ source, signal, give });
				if (source === 'broken') controller.error(new Error('Live stream unavailable.'));
				else signal.addEventListener('abort', () => controller.close());
			}
		});
	return { opened, connect };
}

/** A page that shows the pictures of some cameras and what is found on some. */
function page(
	t: TestContext,
	view: LiveView,
	pictures: string[],
	frames: string[],
	connect = connections().connect
) {
	const leave = new AbortController();
	const reader = createLiveStream(
		view,
		pictures.map((id) => ({ id, source: id })),
		frames,
		connect,
		leave.signal
	).getReader();
	t.after(() => reader.cancel());
	const records = new LiveRecords();
	const received: LiveRecord[] = [];
	const next = async () => {
		while (!received.length) {
			const { value, done } = await reader.read();
			if (done) return 'closed';
			received.push(...records.read(value));
		}
		const { camera, picture, frame } = received.shift()!;
		if (picture) return `${camera}: ${text(picture) || 'no more pictures'}`;
		return `${camera}: ${frame ? frame.boxes.map(({ label }) => label).join() : 'unknown'}`;
	};
	return { reader, next, leave };
}

test('a detector is asked for what somebody looks at, once, and no longer than that', async (t) => {
	const view = new LiveView();
	const early = page(t, view, ['shed'], []);
	const { asked } = running(view);
	assert.deepEqual(asked, [{ type: 'watch', pictures: ['shed'], frames: [] }]);
	const map = page(t, view, ['shed'], ['shed', 'pen']);
	assert.deepEqual(asked.at(-1), { type: 'watch', pictures: ['shed'], frames: ['shed', 'pen'] });
	await early.reader.cancel();
	assert.deepEqual(asked.at(-1)?.pictures, ['shed']);
	map.leave.abort();
	assert.deepEqual(asked.at(-1), { type: 'watch', pictures: [], frames: [] });
	view.end();
	page(t, view, ['shed'], []);
	assert.equal(asked.length, 4);
});

test('each page gets the cameras it shows, with what every detector finds there', async (t) => {
	const view = new LiveView();
	const { picture } = running(view, ['shed', 'pen']);
	const shed = page(t, view, ['shed'], ['shed']);
	const pen = page(t, view, ['pen'], []);
	picture('shed', 'shed 1');
	picture('pen', 'pen 1');
	view.take(found('shed'));
	view.take(found('shed', 'mounting', 'detector-2'));
	view.take(found('pen'));
	picture('pen', 'pen 2');
	assert.equal(await shed.next(), 'shed: shed 1');
	assert.equal(await shed.next(), 'shed: cow');
	assert.equal(await shed.next(), 'shed: mounting');
	assert.equal(await pen.next(), 'pen: pen 1');
	assert.equal(await pen.next(), 'pen: pen 2');
});

test('a browser that falls behind gets the newest and misses what was between', async (t) => {
	const view = new LiveView();
	const { picture } = running(view, ['shed', 'pen']);
	const { next } = page(t, view, ['shed', 'pen'], ['shed']);
	for (const number of [1, 2, 3]) {
		picture('shed', `shed ${number}`);
		view.take(found('shed', `cow ${number}`));
		picture('pen', `pen ${number}`);
	}
	// The first was already on its way.
	assert.equal(await next(), 'shed: shed 1');
	assert.deepEqual([await next(), await next(), await next()].sort(), [
		'pen: pen 3',
		'shed: cow 3',
		'shed: shed 3'
	]);
});

test('a camera that the detector reads gets no connection of its own, any other does', async (t) => {
	const view = new LiveView();
	const { connect, opened } = connections();
	const { next } = page(t, view, ['shed', 'pen'], ['shed'], connect);
	assert.deepEqual(
		opened.map(({ source }) => source),
		['shed', 'pen']
	);
	opened[0].give('own 1');
	assert.equal(await next(), 'shed: own 1');

	const { picture } = running(view);
	assert.equal(opened[0].signal.reason, TAKEN);
	assert.equal(opened[1].signal.aborted, false);
	assert.equal(await next(), 'shed: unknown');
	picture('shed', 'detector 1');
	view.take(found('shed'));
	assert.equal(await next(), 'shed: detector 1');
	assert.equal(await next(), 'shed: cow');

	// Boxes that did not leave yet are no longer sent.
	view.take(found('shed'));
	view.take(found('shed', 'late'));
	view.end();
	assert.equal(await next(), 'shed: cow');
	assert.equal(await next(), 'shed: unknown');
	assert.deepEqual(
		opened.map(({ source }) => source),
		['shed', 'pen', 'shed']
	);
	opened[2].give('own 2');
	assert.equal(await next(), 'shed: own 2');
});

test('a page hears of a camera that gives no more pictures, and sees it when it does again', async (t) => {
	t.mock.timers.enable({ apis: ['setTimeout'] });
	const view = new LiveView();
	const { picture } = running(view);
	const { next } = page(t, view, ['shed', 'broken'], []);
	assert.equal(await next(), 'broken: no more pictures');
	t.mock.timers.tick(19_999);
	picture('shed', 'first');
	assert.equal(await next(), 'shed: first');
	t.mock.timers.tick(7_999);
	picture('shed', 'second');
	assert.equal(await next(), 'shed: second');
	t.mock.timers.tick(8_000);
	assert.equal(await next(), 'shed: no more pictures');
	picture('shed', 'back');
	assert.equal(await next(), 'shed: back');
});

test('a page that leaves ends its connections to cameras', async (t) => {
	const view = new LiveView();
	const { connect, opened } = connections();
	const { next, leave } = page(t, view, ['shed', 'pen'], [], connect);
	leave.abort();
	assert.equal(await next(), 'closed');
	assert.deepEqual(
		opened.map(({ signal }) => signal.aborted),
		[true, true]
	);
	const gone = new AbortController();
	gone.abort();
	const late = createLiveStream(
		view,
		[{ id: 'shed', source: 'shed' }],
		[],
		connect,
		gone.signal
	).getReader();
	assert.equal((await late.read()).done, true);
	assert.equal(opened.length, 2);
});
