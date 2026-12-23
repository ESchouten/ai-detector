import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';
import { checked, ContractError, readShared } from '../src/lib/server/contract.ts';
import { IndividualsFolder } from '../src/lib/server/individuals-folder.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { temporaryDirectory } from './support/files.ts';

const sighting = 'a'.repeat(32);

test('a file of an earlier version gets what it lacks and loses what is no longer used', () => {
	const exits = { 'rtsp://camera.local/barn': { 'Robot 1': { exit: [0.5, 0.4], windows: 12 } } };
	assert.deepEqual(checked('exits', { version: 1, exits }).exits['rtsp://camera.local/barn'], {
		'Robot 1': { exit: [0.5, 0.4], columns: 0, rows: 0, seen: null, times: 0, let_outs: [] }
	});
	assert.deepEqual(checked('names', { version: 1, names: { [sighting]: '412' } }), {
		version: 1,
		names: { [sighting]: '412' },
		confirmed: [],
		unnamed: [],
		discarded: []
	});
});

test('what is not as the contract says is refused, and a file that is not there is not', async (t) => {
	const directory = await temporaryDirectory(t, 'contract-');
	assert.equal(await readShared('names', path.join(directory, 'names.json')), null);
	for (const [kind, value] of [
		['names', { version: 2, names: {} }],
		['names', { version: 1, names: { [sighting]: ' ' } }],
		['session', { version: 1, runId: 'run', updatedAt: 'yesterday' }],
		['frame', []]
	] as const)
		assert.throws(() => checked(kind, value), ContractError);
});

test('names that are not understood stay as they are; what the detector writes again says nothing', async (t) => {
	const directory = await temporaryDirectory(t, 'contract-');
	const folder = new IndividualsFolder(directory);
	const names = path.join(directory, 'names.json');
	await writeJson(names, { version: 2, names: { [sighting]: { called: '412' } } });
	const before = await readFile(names, 'utf8');
	await assert.rejects(folder.unname([sighting]), ContractError);
	assert.equal(await readFile(names, 'utf8'), before);

	await writeJson(path.join(directory, 'maps.json'), { version: 2, maps: [] });
	assert.deepEqual(await folder.maps(), []);
});
