import assert from 'node:assert/strict';
import { readdir, stat } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';
import { readJson, writeJson } from '../src/lib/server/json-file.ts';
import { temporaryDirectory } from './support/files.ts';

test('settings replacements remain private and leave only the completed JSON file', async (t) => {
	const directory = await temporaryDirectory(t, 'ai-settings-');
	const file = path.join(directory, 'settings', 'state.json');
	assert.equal(await readJson(file), null);
	await writeJson(file, { enabled: false });
	await writeJson(file, { enabled: true, label: 'Mañana' });
	assert.deepEqual(await readJson(file), { enabled: true, label: 'Mañana' });
	assert.deepEqual(await readdir(path.dirname(file)), ['state.json']);
	if (process.platform !== 'win32') assert.equal((await stat(file)).mode & 0o777, 0o600);
});
