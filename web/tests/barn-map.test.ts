import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { LiveBox, LiveFrame } from '../src/lib/generated/contract.ts';
import { apart, onMap, whereabouts, type BarnMap, type Point } from '../src/lib/barn-map.ts';

const degrees = (angle: number) => (angle * Math.PI) / 180;
const image = { width: 1000, height: 600 };
/** Straight down at the floor from 4 metres above it: 400 pixels of its picture are a metre at the
 * middle of an individual. */
const above = { focal: 2.56, bend: 0, tilt: degrees(90), roll: 0, height: 4, turn: degrees(-90) };

const near = (actual: Point, expected: Point, off = 1e-3) =>
	assert.ok(
		Math.hypot(actual[0] - expected[0], actual[1] - expected[1]) < off,
		`${actual} is not at ${expected}`
	);

/** Two cameras side by side, whose pictures overlap by half. */
const map: BarnMap = {
	kind: 'cow',
	picture: 'map.webp',
	drawn: 0,
	width: 10,
	height: 8,
	size: 1.6,
	level: 0.8,
	cameras: [
		{ id: 'left', name: 'Left', view: { ...above, x: 4, y: 4 }, exits: [] },
		{ id: 'right', name: 'Right', view: { ...above, x: 5.25, y: 4 }, exits: [] }
	]
};

function box(track_id: number, x: number, y: number, name?: string | null): LiveBox {
	const identity =
		name === undefined ? null : { kind: 'cow', sighting: 'a'.repeat(32), name, candidates: [] };
	const outline: Point[] = [
		[x - 50, y - 50],
		[x + 50, y - 50],
		[x + 50, y + 50]
	];
	return {
		...{ x1: x - 50, y1: y - 50, x2: x + 50, y2: y + 50 },
		...{ label: 'cow', confidence: 0.9, track_id, outline, identity }
	};
}

const frame = (camera: string, ...boxes: LiveBox[]) =>
	({ camera, detector: 'cow', image, boxes }) as unknown as LiveFrame;

test('a place is on the map where the detector has it', () => {
	// The same camera and points as in the detector's test_views.py.
	const view = {
		...{ focal: 1.2, bend: 0.8, tilt: degrees(30), roll: degrees(10) },
		...{ height: 3, x: 2, y: 5, turn: degrees(40) }
	};
	const at = (x: number, y: number) => onMap(view, [500 + 500 * x, 300 + 500 * y], image, 0.8)!.at;
	near(at(0, 0), [4.919, 7.449]);
	near(at(0.5, 0.3), [2.919, 7.894]);
	near(at(-0.6, -0.1), [6.429, 5.579]);
	// Above the horizon there is no floor.
	assert.equal(onMap({ ...view, roll: 0 }, [500, -500], image, 0.8), null);
});

test('a named individual that two cameras show is on the map once, between both', () => {
	const shown = whereabouts(map, [
		frame('left', box(1, 750, 300, '412')),
		frame('right', box(8, 270, 300, '412'))
	]);
	assert.deepEqual(
		shown.map(({ key }) => key),
		['412']
	);
	near(shown[0].at, [4.65, 4], 0.02);
});

test('one without a name is on the map where no other camera shows anyone', () => {
	const shown = whereabouts(map, [
		frame('left', box(1, 750, 300, '412'), box(2, 700, 300, null), box(3, 100, 300)),
		frame('right', box(8, 250, 300, null), box(9, 900, 300, null))
	]);
	// Number 8 stands where the left camera shows 412; number 2 is beside it on one camera.
	assert.deepEqual(shown.map(({ key }) => key).sort(), [
		'412',
		'left#cow#2',
		'left#cow#3',
		'right#cow#9'
	]);
});

test('what only a detector that follows nobody draws is not on the map', () => {
	const mounting = { ...box(1, 500, 300), outline: [] };
	assert.deepEqual(whereabouts(map, [frame('left', mounting)]), []);
});

test('names of individuals close together are drawn beside each other, as near as they can', () => {
	const size: Point = [2, 0.5];
	const drawn = [
		{ at: [5, 4] as Point, size },
		{ at: [5.5, 4.2] as Point, size },
		{ at: [2, 7] as Point, size }
	];
	const places = apart(map, drawn);
	near(places[0], [5, 3.85]);
	near(places[1], [5.5, 4.35]);
	assert.deepEqual(places[2], [2, 7]);
});

test('a name is drawn whole at the side of the map, also when another is pushed there', () => {
	const size: Point = [2, 0.5];
	const drawn = [
		{ at: [9.9, 7.9] as Point, size },
		{ at: [9.9, 7.8] as Point, size }
	];
	const places = apart(map, drawn).sort((a, b) => a[1] - b[1]);
	near(places[0], [9, 7.25], 0.01);
	near(places[1], [9, 7.75], 0.01);
});

test('a crowd that does not fit on the map stays on it', () => {
	const crowd = Array.from({ length: 40 }, () => ({ at: [5, 4] as Point, size: [4, 2] as Point }));
	for (const [x, y] of apart(map, crowd)) assert.ok(x >= 2 && x <= 8 && y >= 1 && y <= 7);
});
