import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import type * as v from 'valibot';
import type { recipientInput } from '../src/lib/configuration.ts';
import { ConfigurationStore } from '../src/lib/server/configuration/store.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { fakeRuntime, settingsStore } from './support/configuration.ts';

const phone = { name: 'Phone', token: 'token', chat: 'chat' };
const saved = {
	cameras: { barn: { name: 'Barn', source: 'rtsp://camera.test/live' } },
	recipients: { 'recipient-1': phone, 'recipient-2': { ...phone, name: 'Group', chat: 'group' } },
	detectors: Object.fromEntries(
		['Calving', 'Mounting', 'Snapshots'].map((name, index) => [
			`detector-${index + 1}`,
			{ name, cameras: { barn: {} }, exporters: { disk: {} } }
		])
	)
};

async function fixture(t: Parameters<typeof settingsStore>[0], config: object = saved) {
	const { calls, runtime } = fakeRuntime();
	const opened = await settingsStore(t, runtime);
	await writeJson(opened.files.config, config);
	return { ...opened, calls };
}

/** The recipients that each detector alerts, in the order of the detectors. */
const alerts = async (store: ConfigurationStore) =>
	Object.values((await store.read()).detectors).map(({ exporters }) => exporters.telegram);

test('a recipient alerts the chosen detectors, each with its own delivery options', async (t) => {
	const { store } = await fixture(t);
	const before = await store.read();
	const choose = (detectors?: string[]) =>
		store.saveRecipient({ id: 'recipient-1', recipient: phone, detectors, received: false });
	await choose(['detector-1', 'detector-2']);
	assert.deepEqual(await alerts(store), [
		[{ recipient: 'recipient-1' }],
		[{ recipient: 'recipient-1' }],
		[]
	]);
	const { 'detector-1': calving } = (await store.read()).detectors;
	const own = { recipient: 'recipient-1', alert_every: 3, include_video: false };
	const group = { recipient: 'recipient-2' };
	calving.exporters.telegram = [own, group];
	await store.saveDetector({ id: 'detector-1', detector: calving });

	await choose(['detector-1', 'detector-3']);
	assert.deepEqual(await alerts(store), [[own, group], [], [{ recipient: 'recipient-1' }]]);
	// Without a choice, they stay as they are.
	await choose();
	assert.deepEqual(await alerts(store), [[own, group], [], [{ recipient: 'recipient-1' }]]);
	await choose([]);
	assert.deepEqual(await alerts(store), [[group], [], []]);
	const after = await store.read();
	assert.deepEqual({ ...after, detectors: {} }, { ...before, detectors: {} });
	assert.deepEqual(after.detectors['detector-2'], before.detectors['detector-2']);
	await assert.rejects(choose(['detector-9']), /no longer exists/);

	await store.deleteRecipient('recipient-2');
	assert.deepEqual(await alerts(store), [[], [], []]);
	await assert.rejects(store.deleteRecipient('recipient-2'), /no longer exists/);
});

test('a new or changed connection is saved only after its test alert arrived', async (t) => {
	const { files, store } = await fixture(t);
	const before = await readFile(files.config, 'utf8');
	const save = (input: Partial<v.InferOutput<typeof recipientInput>>) =>
		store.saveRecipient({ recipient: phone, received: false, ...input });
	const id = 'recipient-1';
	for (const recipient of [
		{ ...phone, token: 'changed' },
		{ ...phone, chat: 'changed' }
	]) {
		await assert.rejects(save({ recipient: { ...recipient, name: 'New' } }), /Confirm that you/);
		await assert.rejects(save({ id, recipient }), /Confirm that you/);
	}
	const received = true;
	await assert.rejects(save({ received, recipient: { ...phone, name: 'New' } }), /already exists/);
	await assert.rejects(save({ received, recipient: { ...phone, chat: 'new' } }), /already exists/);
	await assert.rejects(save({ received, id: 'recipient-9' }), /no longer exists/);
	await assert.rejects(save({ received, recipient: { ...phone, token: '' } }), /token/);
	assert.equal(await readFile(files.config, 'utf8'), before);

	assert.equal(
		await save({ received, recipient: { ...phone, name: 'New', chat: 'new' } }),
		'recipient-3'
	);
	await save({ received, id, recipient: { ...phone, token: 'changed' } });
	assert.equal((await store.read()).recipients[id].token, 'changed');
});

test('quiet hours belong to the recipient', async (t) => {
	const { store } = await fixture(t);
	const quiet = { start: '22:00', end: '06:00' };
	const save = (recipient: object) =>
		store.saveRecipient({ id: 'recipient-1', recipient, received: false });
	await save({ ...phone, quiet });
	assert.deepEqual((await store.read()).recipients['recipient-1'], { ...phone, quiet });
	await assert.rejects(save({ ...phone, quiet: { ...quiet, start: '25:00' } }), /quiet\/start/);
	// Clearing the times gives sound at any hour again.
	await save(phone);
	assert.deepEqual((await store.read()).recipients['recipient-1'], phone);
});

test('the phone alarm rings for the chosen detectors until it is removed', async (t) => {
	const hook = { url: 'https://farm.example/hook' };
	const { store } = await fixture(t);
	const { 'detector-1': calving } = (await store.read()).detectors;
	calving.exporters.webhook = [hook];
	await store.saveDetector({ id: 'detector-1', detector: calving });
	const rings = async () =>
		Object.values((await store.read()).detectors).map(({ exporters }) => exporters.alarm);

	const topic = 'aidetector-fixture';
	await store.saveAlarm({ topic, detectors: ['detector-1', 'detector-3'] });
	assert.deepEqual((await store.read()).alarm, { topic });
	assert.deepEqual(await rings(), [true, false, true]);
	await store.saveAlarm({ topic, detectors: ['detector-2'] });
	assert.deepEqual(await rings(), [false, true, false]);
	await assert.rejects(store.saveAlarm({ topic, detectors: ['detector-9'] }), /no longer exists/);

	await store.deleteAlarm();
	const after = await store.read();
	assert.equal(after.alarm, undefined);
	assert.deepEqual(await rings(), [false, false, false]);
	assert.deepEqual(after.detectors['detector-1'].exporters.webhook, [hook]);
});

test('notices of cameras that stopped are chosen, and do not restart detection', async (t) => {
	const { store, calls } = await fixture(t);
	await assert.rejects(store.saveAlarmOutages(true), /Set up the phone alarm first/);
	const topic = 'aidetector-fixture';
	await store.saveAlarm({ topic, detectors: ['detector-1'] });
	calls.length = 0;
	for (const outages of [true, false]) {
		await store.saveAlarmOutages(outages);
		assert.deepEqual((await store.read()).alarm, { topic, outages });
	}
	assert.deepEqual(calls, []);
	// Another topic keeps the choice.
	await store.saveAlarm({ topic: 'aidetector-new', detectors: [] });
	assert.deepEqual((await store.read()).alarm, { topic: 'aidetector-new', outages: false });
});
