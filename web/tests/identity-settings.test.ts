import assert from 'node:assert/strict';
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import * as v from 'valibot';
import { placeInput } from '../src/lib/individuals.ts';
import type { Config, IdentityPreset, Watched } from '../src/lib/schema.ts';
import {
	identityVersion,
	newerIdentity,
	presetFile
} from '../src/lib/server/configuration/followed-presets.ts';
import { identityFromFile } from '../src/lib/server/configuration/preset-files.ts';
import { readerCameras } from '../src/lib/server/configuration/readers.ts';
import type { ConfigurationStore } from '../src/lib/server/configuration/store.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import {
	cowIndividuals,
	fakeRuntime,
	readerRules,
	settingsStore
} from './support/configuration.ts';

const connection = { url: 'http://192.168.1.20:8099', token: '' };
const exit: [number, number] = [0.45, 0.4];
const reading = (finder: string) => ({
	readers: { 'ear-tag': { finder, reader: 'reader.onnx', ...readerRules } }
});
const follows = (model: string) => ({ yolo: { model, task: 'segment', tracking: true } });
const cow = (changes?: Parameters<typeof cowIndividuals>[0]) =>
	identityFromFile('cow.json', {
		individuals: cowIndividuals(changes),
		detector: follows('yolo26m-seg.pt')
	});

/** Turns identities on as a person does, who by default lets them follow the preset. */
const turnOn = (
	store: ConfigurationStore,
	preset: IdentityPreset,
	watched?: Watched,
	autoUpdate = true
) => {
	const [id, mode = ''] = preset.id.split('.');
	return store.saveIdentity(preset, { id, mode, watched, autoUpdate });
};
const turnOff = (store: ConfigurationStore) =>
	store.saveIdentity(null, { id: null, mode: '', autoUpdate: true });

/** A store with two cameras. */
async function twoCameras(t: TestContext) {
	const { calls, runtime } = fakeRuntime();
	const kept = await settingsStore(t, runtime);
	const barn = await kept.store.saveCamera({ name: 'Barn', source: 'rtsp://camera.local/barn' });
	const yard = await kept.store.saveCamera({ name: 'Yard', source: 'rtsp://camera.local/yard' });
	return { ...kept, calls, barn, yard };
}

test('a place is marked in the picture of a camera, and stays with it', async (t) => {
	const { store, calls, barn } = await twoCameras(t);
	const placesOn = async () => (await store.read()).cameras[barn].exits?.agrigate;
	const agrigate = async () => (await store.read()).providers?.agrigate;
	await assert.rejects(store.saveIdentityProvider(connection), /Turn on identities/);

	await turnOn(store, cow(), { [barn]: {} });
	await store.saveIdentityProvider(connection);
	assert.deepEqual(await agrigate(), { url: connection.url, token: null });
	await store.savePlace({ camera: barn, place: 'Robot 1', exit });
	await store.savePlace({ camera: barn, place: 'Robot 2', exit });
	await assert.rejects(
		store.savePlace({ camera: 'removed', place: 'Robot 1', exit }),
		/no longer exists/
	);
	// Changing the connection, or the camera's address, keeps what is marked.
	await store.saveIdentityProvider({ ...connection, token: 'farm-secret' });
	assert.deepEqual(await agrigate(), { url: connection.url, token: 'farm-secret' });
	await store.saveCamera({ id: barn, name: 'Barn', source: 'rtsp://camera.local/moved' });
	assert.deepEqual(await placesOn(), { 'Robot 1': exit, 'Robot 2': exit });
	await store.savePlace({ camera: barn, place: 'Robot 2', exit: null });
	assert.deepEqual(await placesOn(), { 'Robot 1': exit });
	await store.savePlace({ camera: barn, place: 'Robot 1', exit: null });
	assert.equal('exits' in (await store.read()).cameras[barn], false);

	// Setting 'auto' starts the detector again even when the setting already holds 'auto', because
	// the detector reads exits.json only as it starts (e.g. after Find again forgets a saved exit).
	calls.length = 0;
	await store.savePlace({ camera: barn, place: 'Robot 1', exit: 'auto' });
	await store.savePlace({ camera: barn, place: 'Robot 1', exit: 'auto' });
	assert.deepEqual(calls, ['validate', 'apply', 'validate', 'apply']);

	// Disconnected, the places are there for the next time.
	await store.saveIdentityProvider(null);
	assert.equal(await agrigate(), undefined);
	assert.deepEqual(await placesOn(), { 'Robot 1': 'auto' });
});

test('an exit is a point in the picture, found automatically, or none', () => {
	const accepts = (exit: unknown) =>
		v.safeParse(placeInput, { camera: 'barn', place: 'Robot 2', exit }).success;
	for (const valid of [exit, 'auto', null]) assert.equal(accepts(valid), true);
	for (const invalid of [false, true, 'Auto', [0.5], [0.5, 1.1]])
		assert.equal(accepts(invalid), false);
});

test('identities are turned on from a preset and follow it, and what is the installation’s own stays', async (t) => {
	const { files, store, barn } = await twoCameras(t);
	const model = (version: number) => `https://models.example.test/herd-${version}.onnx`;
	const first = cow({ model: model(1) });
	await turnOn(store, first, { [barn]: {} });
	const individuals = async () => {
		const { preset, ...settings } = (await store.read()).individuals!;
		return { preset, settings };
	};
	const following = {
		id: 'cow',
		mode: null,
		version: identityVersion(first.individuals, first.detector),
		auto_update: true,
		detector: 'detector-1'
	};
	assert.deepEqual(await individuals(), { preset: following, settings: first.individuals });

	// A connection and a place are no change to what the preset set.
	await store.saveIdentityProvider(connection);
	await store.savePlace({ camera: barn, place: 'Robot 1', exit });
	assert.equal(newerIdentity(await store.read(), [first]), undefined);

	// A newer file names another model and has a reader too.
	const newer = cow({ model: model(2), ...reading('words.pt') });
	assert.equal(newerIdentity(await store.read(), [newer]), newer);
	assert.equal(await store.followIdentity(newer), true);
	const version = identityVersion(newer.individuals, newer.detector);
	assert.deepEqual(await individuals(), {
		preset: { ...following, version },
		settings: newer.individuals
	});
	const { cameras, providers } = await store.read();
	assert.deepEqual(providers, { agrigate: { url: connection.url, token: null } });
	assert.deepEqual(cameras[barn].exits, { agrigate: { 'Robot 1': exit } });
	assert.equal(await store.followIdentity(newer), false);

	// With updating switched off they keep the settings they have, by themselves and when saved.
	const newest = cow({ model: model(3) });
	await turnOn(store, newest, undefined, false);
	assert.deepEqual(await individuals(), {
		preset: { ...following, version, auto_update: false },
		settings: newer.individuals
	});
	assert.equal(newerIdentity(await store.read(), [newest]), undefined);
	assert.equal(await store.followIdentity(newest), false);
	await turnOn(store, newer);
	assert.equal((await individuals()).preset?.auto_update, true);

	// Settings changed in config.json are the installation's own: no preset updates them.
	const saved = await store.read();
	saved.individuals!.precision = 0.95;
	await writeJson(files.config, saved);
	assert.equal((await individuals()).preset, undefined);
	assert.equal(newerIdentity(await store.read(), [first]), undefined);

	await turnOff(store);
	assert.equal((await store.read()).individuals, undefined);
});

test('an identity that brings its detector is turned on for the cameras a person chooses', async (t) => {
	const { store, barn, yard } = await twoCameras(t);
	const detectors = async () =>
		Object.values((await store.read()).detectors).map(({ name, yolo, cameras }) => [
			name,
			yolo?.model,
			cameras
		]);
	await assert.rejects(turnOn(store, cow()), /Choose at least one camera/);
	await assert.rejects(turnOn(store, cow(), { unknown: {} }), /no longer exists/);
	await turnOn(store, cow(), { [barn]: {} });
	assert.deepEqual(await detectors(), [['Cow', 'yolo26m-seg.pt', { [barn]: {} }]]);

	// Another camera, and then another preset with a lighter model: the detector stays where it is.
	const both = { [barn]: {}, [yard]: {} };
	await turnOn(store, cow(), both);
	const light = identityFromFile('cow.low-power.json', {
		individuals: cowIndividuals(),
		detector: follows('yolo26s-seg.pt')
	});
	assert.equal(light.name, 'Cow Low Power');
	await turnOn(store, light);
	assert.deepEqual(await detectors(), [['Cow Low Power', 'yolo26s-seg.pt', both]]);
	const { individuals } = await store.read();
	assert.equal(presetFile(individuals!.preset!), 'cow.low-power');

	// It is the identities' own: changed with them, and gone only with them.
	const { 'detector-1': detector } = (await store.read()).detectors;
	const renamed = { id: 'detector-1', detector: { ...detector, name: 'Cows' } };
	await assert.rejects(store.saveDetector(renamed), /under Identities/);
	await assert.rejects(store.deleteDetector('detector-1'), /under Identities/);

	// Turning off removes it, and keeps the connection and what is marked for the next time.
	await store.saveIdentityProvider(connection);
	await store.savePlace({ camera: barn, place: 'Robot 1', exit });
	await turnOff(store);
	const off = ({ detectors, individuals }: Config) => [detectors, individuals];
	let saved = await store.read();
	assert.deepEqual(off(saved), [{}, undefined]);
	assert.deepEqual(saved.providers, { agrigate: { url: connection.url, token: null } });
	assert.deepEqual(saved.cameras[barn].exits, { agrigate: { 'Robot 1': exit } });
	const area: [number, number][] = [
		[0.1, 0.2],
		[0.4, 0.2],
		[0.4, 0.9]
	];
	const part = { [barn]: { area } } as Watched;
	await turnOn(store, cow(), part);
	assert.deepEqual(await detectors(), [['Cow', 'yolo26m-seg.pt', part]]);

	// So does a preset that names nobody at places, with which no provider can be connected.
	const { places, ...elsewhere } = cowIndividuals();
	assert.ok(places);
	const dog = identityFromFile('dog.json', {
		individuals: { ...elsewhere, labels: ['dog'] },
		detector: follows('yolo26s-seg.pt')
	});
	await turnOn(store, dog);
	saved = await store.read();
	assert.deepEqual(saved.providers, { agrigate: { url: connection.url, token: null } });
	assert.deepEqual(saved.cameras[barn].exits, { agrigate: { 'Robot 1': exit } });
	await assert.rejects(store.saveIdentityProvider(connection), /names nobody at places/);

	// Without the only camera they were followed on, identities are off.
	await store.removeCamera(barn);
	assert.deepEqual(off(await store.read()), [{}, undefined]);
});

test('the readers read the cameras a person switches on, also when the preset or a camera changes', async (t) => {
	const { files, store, barn, yard } = await twoCameras(t);
	const both = { [barn]: {}, [yard]: {} };
	const read = async () => readerCameras(await store.read());

	// Without a reader there is nothing to switch on.
	await turnOn(store, cow(), both);
	assert.equal(await read(), null);
	await assert.rejects(store.saveReaderCameras([barn]), /has no reader/);

	// The preset's reader reads no camera until one is switched on, which is not a change to it.
	const tagged = cow(reading('words.pt'));
	await turnOn(store, tagged, both);
	assert.deepEqual(await read(), []);
	await store.saveReaderCameras([yard]);
	assert.deepEqual(await read(), [yard]);
	assert.equal(newerIdentity(await store.read(), [tagged]), undefined);
	await assert.rejects(store.saveReaderCameras(['gone']), /no longer exists/);

	// A newer preset and a camera's new address leave the choice as it is.
	const newer = cow(reading('finer-words.pt'));
	assert.equal(await store.followIdentity(newer), true);
	await store.saveCamera({ id: yard, name: 'Yard', source: 'rtsp://192.168.1.41/yard' });
	const saved = await store.read();
	assert.equal(saved.individuals?.readers?.['ear-tag'].finder, 'finer-words.pt');
	assert.deepEqual(await read(), [yard]);

	// So do settings this version cannot read, which take the preset's again.
	const unread = { ...saved, individuals: { ...saved.individuals, compared_max: 10 } };
	await writeJson(files.config, unread);
	assert.equal(await store.refitIdentity(async () => [newer]), true);
	assert.deepEqual(await store.read(), saved);

	// Only cameras the individuals are followed on are read, and one that is gone is forgotten.
	await store.saveReaderCameras([barn, yard]);
	await turnOn(store, newer, { [barn]: {} });
	assert.deepEqual(await read(), [barn]);
	await store.removeCamera(yard);
	assert.deepEqual(await read(), [barn]);
	await store.saveReaderCameras([]);
	assert.deepEqual(await read(), []);
});

test('identities that follow a preset take its settings again when this version cannot read the saved ones', async (t) => {
	const { directory, files, store, barn } = await twoCameras(t);
	const preset = cow();
	await turnOn(store, preset, { [barn]: {} });
	await store.saveIdentityProvider(connection);
	await store.savePlace({ camera: barn, place: 'Robot 1', exit });
	const fitting = await store.read();
	assert.equal(await store.refitIdentity(async () => [preset]), false);

	// As a version before this one saved them: a number it did not know, and one it had.
	const { pictures, ...individuals } = fitting.individuals!;
	const older = {
		...fitting,
		individuals: {
			...individuals,
			pictures: { ...pictures, alike_max: undefined },
			compared_max: 10
		}
	};
	await writeJson(files.config, older);
	const unreadable = () => assert.rejects(store.read(), /individuals.*(alike_max|compared_max)/);
	await unreadable();
	assert.equal(await store.refitIdentity(async () => []), false);
	await unreadable();

	assert.equal(await store.refitIdentity(async () => [preset]), true);
	assert.deepEqual(await store.read(), fitting);
	const kept = (await readdir(directory)).find((name) => /^config\.json\..*\.invalid$/.test(name));
	assert.equal(
		JSON.parse(await readFile(path.join(directory, kept!), 'utf8')).individuals.compared_max,
		10
	);

	// Settings of the installation's own follow no preset, and stay as they are.
	await writeJson(files.config, {
		...older,
		individuals: { ...older.individuals, preset: undefined }
	});
	assert.equal(await store.refitIdentity(async () => [preset]), false);
	await unreadable();
});
