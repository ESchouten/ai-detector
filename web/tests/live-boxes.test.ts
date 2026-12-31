import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
	detectionBoxLabel,
	identityLabel,
	isIndividual,
	nameOnLeft,
	pictureFit
} from '../src/lib/live-boxes.ts';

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

test('a box shows the name it is recognised by, and every name it resembles when unsure', () => {
	const identity = {
		kind: 'cow',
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
	const unnamed = { kind: 'cow', sighting: 'a'.repeat(32), name: null, candidates: [] };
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
