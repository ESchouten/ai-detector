import assert from 'node:assert/strict';
import { test } from 'node:test';
import path from 'node:path';
import { dataDirectory } from './paths.ts';

test('an explicit data directory replaces the one of this system', (t) => {
	const previous = process.env.AIDETECTOR_DATA_DIR;
	t.after(() => {
		if (previous === undefined) delete process.env.AIDETECTOR_DATA_DIR;
		else process.env.AIDETECTOR_DATA_DIR = previous;
	});
	process.env.AIDETECTOR_DATA_DIR = 'sample-data';
	assert.equal(dataDirectory(), path.resolve('sample-data'));
});
