import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import * as v from 'valibot';
import { cameraInput } from '../src/lib/configuration.ts';
import { setupStep } from '../src/lib/setup.ts';
import { cameraId } from '../src/lib/server/configuration/cameras.ts';
import { ConfigurationStore } from '../src/lib/server/configuration/store.ts';
import { addMonitoredCamera, detectorOn, settingsStore } from './support/configuration.ts';

const source = 'rtsp://farmer:secret@camera.test/yard';
const yard = {
	name: 'Yard',
	source,
	onvif: { address: 'http://camera.test/onvif/device_service', profile: 'yard' }
};
const entrance = { name: 'Entrance', source: 'rtsp://camera.test/entrance' };
const device = { mac: 'a4:14:37:0b:2c:9e' };

async function fixture(t: TestContext) {
	const { files, store } = await settingsStore(t);
	const { camera, detector } = await addMonitoredCamera(store, yard, 'general');
	return { files, store, camera, detector };
}

test('setup resumes from saved settings and always connects cameras first', () => {
	for (const requested of [null, 'cameras', 'detectors', 'finish', 'unknown'])
		assert.equal(setupStep(requested, 0, 0), 'cameras');
	assert.equal(setupStep(null, 2, 0), 'detectors');
	assert.equal(setupStep(null, 2, 1), 'finish');
	assert.equal(setupStep('cameras', 2, 1), 'cameras');
	assert.equal(setupStep('detectors', 2, 1), 'detectors');
	assert.equal(setupStep('finish', 2, 0), 'finish');
});

test('a camera keeps its ID, its detectors and its area at another address, not what was found there', async (t) => {
	const { files, store, camera, detector } = await fixture(t);
	assert.equal(camera, cameraId(source));
	const area: [number, number][] = [
		[0, 0],
		[1, 0],
		[1, 0.5]
	];
	const settings = (await store.read()).detectors[detector];
	await store.saveDetector({
		id: detector,
		detector: { ...settings, cameras: { [camera]: { area } } }
	});
	await store.rememberCameraDevice(camera, source, device);
	// What was learned at an address that is no longer the camera's says nothing.
	await store.rememberCameraDevice(camera, 'rtsp://camera.test/old', { mac: 'other' });

	await store.saveCamera({ id: camera, name: 'Main yard', source });
	const reopened = new ConfigurationStore(files);
	assert.deepEqual((await reopened.read()).cameras[camera], { ...yard, name: 'Main yard', device });

	const moved = 'rtsp://farmer:new-password@camera.test/yard';
	await store.saveCamera({ id: camera, name: 'Yard', source: moved, onvif: yard.onvif });
	const after = await store.read();
	assert.deepEqual(after.cameras, { [camera]: { ...yard, source: moved } });
	assert.deepEqual(after.detectors[detector].cameras, { [camera]: { area } });
	await store.saveCamera({ id: camera, name: 'Yard', source: moved, onvif: null });
	assert.deepEqual((await store.read()).cameras[camera], { name: 'Yard', source: moved });

	// Another camera at the address it left gets an ID of its own.
	const added = await store.saveCamera({ name: 'New', source });
	assert.notEqual(added, camera);
	assert.match(added, /^[0-9a-f]{12}$/);
	assert.equal(Object.keys((await store.read()).cameras).length, 2);
});

test('two cameras have neither the same address nor the same name', async (t) => {
	const { store, camera } = await fixture(t);
	const other = await store.saveCamera(entrance);
	const before = await store.read();
	for (const [input, message] of [
		[{ name: 'Double', source }, /already saved/],
		[{ id: other, name: 'Entrance', source }, /already saved/],
		[{ id: other, ...entrance, name: 'Yard' }, /name already exists/],
		[{ id: 'gone', name: 'Gone', source: '0' }, /no longer exists/]
	] as const)
		await assert.rejects(store.saveCamera(input), message);
	assert.deepEqual(await store.read(), before);
	assert.equal(camera in before.cameras, true);
});

test('removing a camera takes the detectors along that watched no other', async (t) => {
	const { store, camera, detector } = await fixture(t);
	const other = await store.saveCamera(entrance);
	const both = await store.saveDetector({
		detector: detectorOn([camera, other], { name: 'Both' })
	});
	await store.removeCamera(camera);
	const { cameras, detectors } = await store.read();
	assert.deepEqual(Object.keys(cameras), [other]);
	assert.equal(detector in detectors, false);
	assert.deepEqual(detectors[both].cameras, { [other]: {} });
	await assert.rejects(store.removeCamera(camera), /no longer exists/);
});

test('camera input holds no secrets beside the address, and nothing that is not asked', () => {
	assert.equal(v.safeParse(cameraInput, yard).success, true);
	for (const address of [
		'http://farmer:secret@camera.test/onvif',
		'http://camera.test?token=secret',
		'http://camera.test/#secret',
		'rtsp://camera.test/live'
	])
		assert.equal(v.safeParse(cameraInput, { ...yard, onvif: { address } }).success, false);
	assert.equal('device' in v.parse(cameraInput, { ...yard, device }), false);
});
