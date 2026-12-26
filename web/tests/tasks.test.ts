import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { GEMINI_MODELS } from '../src/lib/ai-check.ts';
import { presetVersion } from '../src/lib/server/configuration/followed-presets.ts';
import { identityFromFile } from '../src/lib/server/configuration/preset-files.ts';
import { camerasDetecting, camerasRecognising } from '../src/lib/server/configuration/tasks.ts';
import { tickSaved } from '../src/lib/setup.ts';
import { cowIndividuals, readTestPresets, settingsStore } from './support/configuration.ts';

/** Three cameras to set up, and the presets of what can be done on them. */
async function setup(t: TestContext) {
	const { store } = await settingsStore(t);
	const [barn, pen, yard] = [
		await store.saveCamera({ name: 'Barn', source: 'rtsp://camera.test/barn' }),
		await store.saveCamera({ name: 'Pen', source: 'rtsp://camera.test/pen' }),
		await store.saveCamera({ name: 'Yard', source: 'rtsp://camera.test/yard' })
	];
	const presets = await readTestPresets();
	const [heat, calving] = ['cow-catcher', 'calving-catcher'].map((preset) =>
		presets.find(({ id }) => id === preset)!
	);
	const cows = identityFromFile('cow.json', {
		individuals: { cow: cowIndividuals() },
		detector: { yolo: { model: 'yolo26m-seg.pt', task: 'segment', tracking: true } }
	});
	return { store, barn, pen, yard, heat, calving, cows };
}

test('what is ticked for a camera is done by detectors that follow the presets for it', async (t) => {
	const { store, barn, pen, heat, calving, cows } = await setup(t);
	await store.saveTasks([
		{ preset: heat, cameras: [barn, pen] },
		{ preset: calving, cameras: [pen] },
		{ preset: cows, cameras: [barn] }
	]);
	const config = await store.read();
	const { 'detector-1': first, 'detector-2': second } = config.detectors;
	assert.equal(first.name, 'Cow Catcher');
	assert.equal(first.preset?.id, 'cow-catcher');
	assert.deepEqual(first.exporters.disk, heat.detector.exporters.disk);
	assert.equal(second.name, 'Calving Catcher');
	assert.deepEqual(camerasDetecting(config, 'cow-catcher'), [barn, pen]);
	assert.deepEqual(camerasDetecting(config, 'calving-catcher'), [pen]);
	assert.deepEqual(camerasRecognising(config, 'cow'), [barn]);

	await store.saveTasks([
		{ preset: heat, cameras: [] },
		{ preset: calving, cameras: [] },
		{ preset: cows, cameras: [] }
	]);
	const { detectors, individuals } = await store.read();
	assert.deepEqual([detectors, individuals], [{}, {}]);
});

test('ticking other cameras keeps what was set for a detector and for the cameras that stay', async (t) => {
	const { store, barn, pen, yard, heat } = await setup(t);
	await store.saveTasks([{ preset: heat, cameras: [barn, pen] }]);
	const { 'detector-1': made } = (await store.read()).detectors;
	const area = [
		[0, 0],
		[1, 0],
		[1, 1]
	] as [number, number][];
	const own = { ...made, name: 'Heat', cameras: { [barn]: { area }, [pen]: {} } };
	await store.saveDetector({ id: 'detector-1', detector: own });
	await store.saveDetector({
		detector: { ...made, name: 'Heat outside', cameras: { [yard]: {} } }
	});

	// The first detector takes the camera that is added; a detector without cameras goes.
	await store.saveTasks([{ preset: heat, cameras: [barn, yard] }]);
	const both = (await store.read()).detectors;
	assert.deepEqual(both['detector-1'], { ...own, cameras: { [barn]: { area } } });
	assert.deepEqual(both['detector-2'].cameras, { [yard]: {} });
	await store.saveTasks([{ preset: heat, cameras: [barn, pen] }]);
	const { detectors } = await store.read();
	assert.deepEqual(Object.keys(detectors), ['detector-1']);
	assert.deepEqual(detectors['detector-1'].cameras, { [barn]: { area }, [pen]: {} });
});

test('a detector that is added while the ticks are open is ticked too, and stays when they are saved', async (t) => {
	const { store, barn, pen, yard, heat, calving } = await setup(t);
	const presets = [heat, calving];
	const watched = async () => {
		const config = await store.read();
		return presets.map(({ id }) => camerasDetecting(config, id));
	};
	await store.saveTasks([{ preset: heat, cameras: [barn, pen] }]);
	const before = await watched();
	// Barn is unticked and Yard ticked, not saved yet, when a calving detector is added for Pen.
	const ticked = [[pen, yard], []];
	await store.saveDetector({
		detector: {
			...calving.detector,
			name: 'Calving',
			cameras: { [pen]: {} },
			preset: { id: calving.id, version: presetVersion(calving.detector) }
		}
	});
	const now = tickSaved(ticked, before, await watched());
	assert.deepEqual(now, [[pen, yard], [pen]]);
	await store.saveTasks(presets.map((preset, task) => ({ preset, cameras: now[task] })));
	const { detectors } = await store.read();
	assert.deepEqual(
		Object.values(detectors).map(({ name }) => name),
		['Cow Catcher', 'Calving']
	);
});

test('a detector added in the setup alerts everyone there is to alert, as its preset says', async (t) => {
	const { store, pen, calving } = await setup(t);
	const recipient = await store.saveRecipient({
		recipient: { name: 'Phone', token: 'token', chat: '1' },
		received: true
	});
	await store.saveAlarm({ topic: 'farm-alarm', detectors: [] });
	const connection = await store.saveConnection({
		connection: { name: 'Gemini', model: [...GEMINI_MODELS], key: 'key' }
	});
	await store.saveTasks([{ preset: calving, cameras: [pen] }]);
	const { exporters, vlm } = (await store.read()).detectors['detector-1'];
	assert.equal(vlm[0].connection, connection);
	assert.deepEqual(exporters.telegram, [{ recipient, ...calving.telegram }]);
	assert.equal(exporters.alarm, true);
	await assert.rejects(
		store.saveTasks([{ preset: calving, cameras: ['gone'] }]),
		/camera no longer exists/
	);
});
