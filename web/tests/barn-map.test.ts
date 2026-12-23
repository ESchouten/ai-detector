import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { LiveBox } from '../src/lib/generated/contract.js';
import { Facings, onMap, whereabouts, type BarnMap, type Point } from '../src/lib/barn-map.ts';
import type { CameraOverlayFrame } from '../src/lib/live-preview.ts';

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
	picture: 'map.webp',
	drawn: 0,
	width: 10,
	height: 8,
	size: 1.6,
	level: 0.8,
	cameras: [
		{ id: 'left', label: 'Left', view: { ...above, x: 4, y: 4 }, exits: [] },
		{ id: 'right', label: 'Right', view: { ...above, x: 5.25, y: 4 }, exits: [] }
	]
};

function box(trackId: number, x: number, y: number, name?: string | null): LiveBox {
	const identity = name === undefined ? null : { sighting: 'a'.repeat(32), name, candidates: [] };
	const outline: Point[] = [
		[x - 50, y - 50],
		[x + 50, y - 50],
		[x + 50, y + 50]
	];
	return {
		...{ x1: x - 50, y1: y - 50, x2: x + 50, y2: y + 50 },
		...{ label: 'cow', confidence: 0.9, trackId, outline, identity }
	};
}

const frame = (cameraId: string, ...boxes: LiveBox[]) =>
	({ cameraId, ruleId: 'cow', image, boxes }) as unknown as CameraOverlayFrame;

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
		shown.map(({ key, name }) => ({ key, name })),
		[{ key: '412', name: '412' }]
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

test('an individual faces where it went, turning the short way round', () => {
	const facings = new Facings();
	assert.equal(facings.of('412', [5, 5], 1.6), null);
	assert.equal(facings.of('412', [5.2, 5], 1.6), null);
	// To the left and a little up, and then to the left and a little down.
	const first = facings.of('412', [4, 4.9], 1.6)!;
	assert.ok(first < -3);
	assert.equal(facings.of('412', [4.1, 4.9], 1.6), first);
	const second = facings.of('412', [3, 5], 1.6)!;
	assert.ok(Math.abs(second - first) < 0.3);
	assert.equal(facings.of('233', [3, 5], 1.6), null);
});
