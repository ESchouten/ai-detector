import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { unzipSync } from 'fflate';
import * as v from 'valibot';
import type { Finding } from '../src/lib/generated/contract.js';
import {
	identityInput,
	placeInput,
	providerPlaces,
	suggestsOnly,
	type PicturePoint
} from '../src/lib/individuals.ts';
import { agrigatePlaces, findAgrigate, hostsToAsk } from '../src/lib/server/agrigate.ts';
import {
	identityVersion,
	newerIdentity,
	type Watched
} from '../src/lib/server/configuration/followed-presets.ts';
import { identityFromFile } from '../src/lib/server/configuration/preset-files.ts';
import { readerCameras } from '../src/lib/server/configuration/readers.ts';
import { exportIdentities } from '../src/lib/server/identities-export.ts';
import { IndividualsFolder, SightingMissingError } from '../src/lib/server/individuals-folder.ts';
import { readJson, writeJson } from '../src/lib/server/json-file.ts';
import {
	cowIndividuals,
	fakeRuntime,
	readerRules,
	settingsStore
} from './support/configuration.ts';
import { temporaryDirectory } from './support/files.ts';
import { server } from './support/http.ts';

const id = (digit: string) => digit.repeat(32);

/** The outline of its one picture, as a segmentation model gave it. */
const outline: [number, number][] = [
	[1, 2],
	[30, 2],
	[30, 40]
];

/** How far finding a place's exit is, as the detector keeps it. */
const found = (exit: PicturePoint | null, counted = 0): Finding => ({
	columns: 32,
	rows: 18,
	exit,
	seen: exit,
	times: exit ? 2 : 0,
	let_outs: Array.from({ length: counted }, () => ({
		hits: [40, 41],
		inside: { 40: 1, 41: 1 },
		outside: {},
		seconds_inside: 20,
		seconds_outside: 400
	}))
});

/** A sighting as the detector publishes it. */
async function sighting(directory: string, sightingId: string, seen: string) {
	const folder = path.join(directory, 'sightings', sightingId);
	await mkdir(folder, { recursive: true });
	await writeFile(path.join(folder, 'crop-1.jpg'), 'picture');
	await writeFile(
		path.join(folder, 'sighting.json'),
		JSON.stringify({
			version: 1,
			id: sightingId,
			camera: 'c'.repeat(12),
			label: 'cow',
			track: 1,
			seen,
			event_id: 'e'.repeat(32),
			crops: 1,
			outlines: [outline]
		})
	);
}

test('the floors that cameras share come with their pictures', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.maps(), []);

	const view = { focal: 1, bend: 0, tilt: 1, roll: 0, height: 3, x: 1, y: 2, turn: 0 };
	const map = {
		cameras: { ['a'.repeat(64)]: view },
		width: 12,
		height: 8,
		size: 1.6,
		level: 0.8,
		places: 40
	};
	const name = 'a'.repeat(64);
	await writeFile(path.join(directory, `map-${name}.webp`), 'picture');
	await writeJson(path.join(directory, 'maps.json'), { version: 1, maps: { [name]: map } });

	const [{ picture, drawn, ...kept }] = await folder.maps();
	assert.deepEqual(kept, map);
	assert.ok(Date.now() - drawn < 60_000);
	assert.equal(folder.mapPicture(picture), path.join(directory, `map-${name}.webp`));
	assert.equal(folder.mapPicture('../maps.json'), null);

	await rm(folder.mapPicture(picture)!);
	assert.deepEqual(await folder.maps(), []);
});

test('overview starts empty and lists named individuals newest sighting first', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.overview(), { named: [], hasColour: false });

	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await sighting(directory, id('2'), '2026-10-01T12:05:00');
	await sighting(directory, id('3'), '2026-10-02T08:00:00');
	await folder.name([id('3')], '233');

	assert.deepEqual((await folder.overview()).named, [
		{
			name: '233',
			ids: [id('3')],
			shown: [{ id: id('3'), seen: '2026-10-02T08:00:00', crops: 1, outlines: [outline] }],
			days: 1,
			provided: false
		}
	]);
});

test('naming reuses existing spelling ignoring case, keeping exact match when duplicates pre-exist', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3', '4'])
		await sighting(directory, id(digit), `2026-10-0${digit}T12:00:00`);

	assert.equal(await folder.name([id('1')], 'Bella'), 'Bella');
	assert.equal(await folder.name([id('2')], 'bella'), 'Bella');
	assert.deepEqual(await folder.nameList(), ['Bella']);

	// Pre-existing mixed casings keep an exact match when typed.
	await writeJson(path.join(directory, 'names.json'), {
		version: 1,
		names: { [id('1')]: 'Bella', [id('2')]: 'bella' },
		confirmed: [],
		unnamed: [],
		discarded: []
	});
	assert.equal(await folder.name([id('3')], 'bella'), 'bella');
	assert.equal(await folder.name([id('4')], 'BELLA'), 'Bella');
});

test('naming all sightings of an individual renames it or merges it with another', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3', '4'])
		await sighting(directory, id(digit), `2026-10-0${digit}T12:00:00`);
	await writeJson(path.join(directory, 'provided.json'), {
		version: 1,
		names: {
			[id('3')]: { name: '412', by: 'agrigate' },
			[id('4')]: { name: 'bella', by: 'person' }
		}
	});
	await folder.name([id('1')], 'bella');
	await folder.name([id('2')], 'rosie');
	const named = async () =>
		new Map((await folder.overview()).named.map((individual) => [individual.name, individual]));
	const rename = async (name: string, to: string) =>
		folder.name((await named()).get(name)!.ids, to);

	// A provider would give its name again, so that is not one to rename; what the detector kept
	// of a track a person named is the person's own.
	assert.deepEqual(
		[...(await named()).values()].map(({ name, provided }) => [name, provided]),
		[
			['412', true],
			['bella', false],
			['rosie', false]
		]
	);

	// Its own old spelling is no other name to follow; that of another individual is.
	assert.equal(await rename('bella', 'Bella'), 'Bella');
	assert.equal(await rename('Bella', 'ROSIE'), 'rosie');
	assert.deepEqual((await named()).get('rosie')?.ids, [id('4'), id('2'), id('1')]);
	assert.equal(await rename('rosie', '412'), '412');
	assert.deepEqual(await folder.nameList(), ['412']);
});

test('overview caches immutable sighting summaries beyond the displayed pictures and evicts deleted folders', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	const allIds = Array.from({ length: 14 }, (_, i) => i.toString(16).padStart(32, '0'));
	for (const [index, sightingId] of allIds.entries()) {
		const day = String(index + 1).padStart(2, '0');
		await sighting(directory, sightingId, `2026-10-${day}T12:00:00`);
	}
	await folder.name(allIds, '412');

	const first = await folder.overview();
	assert.equal(first.named[0].ids.length, 14);
	assert.equal(first.named[0].shown.length, 12);
	assert.equal(first.named[0].days, 14);

	// Overwriting an older (unshown) sighting.json is ignored because its summary stays cached.
	await writeFile(path.join(directory, 'sightings', allIds[0], 'sighting.json'), '{corrupt');
	const second = await folder.overview();
	assert.equal(second.named[0].ids.length, 14);
	assert.equal(second.named[0].days, 14);

	// Removing that folder evicts its cached summary on the next overview().
	await rm(path.join(directory, 'sightings', allIds[0]), { recursive: true });
	const third = await folder.overview();
	assert.equal(third.named[0].ids.length, 13);
	assert.equal(third.named[0].days, 13);
});

test('name() rejects a sighting deleted after its summary was cached without overview()', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	assert.ok(await folder.sighting(id('1')));

	await rm(path.join(directory, 'sightings', id('1')), { recursive: true });
	await assert.rejects(folder.name([id('1')], 'Bella'), SightingMissingError);
	await assert.rejects(readFile(path.join(directory, 'names.json')), { code: 'ENOENT' });
	assert.deepEqual(await folder.nameList(), []);
});

test('naming writes the whole names file the detector reads, and a name can be taken off again', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await sighting(directory, id('2'), '2026-10-02T12:00:00');
	await sighting(directory, id('3'), '2026-10-02T13:00:00');

	await Promise.all([folder.name([id('1'), id('2')], '412'), folder.name([id('3')], '87')]);
	const written = JSON.parse(await readFile(path.join(directory, 'names.json'), 'utf8'));
	assert.deepEqual(written, {
		version: 1,
		names: { [id('1')]: '412', [id('2')]: '412', [id('3')]: '87' },
		confirmed: [],
		unnamed: [],
		discarded: []
	});
	const overview = await folder.overview();
	assert.deepEqual(
		overview.named.map((identity) => [identity.name, identity.ids]),
		[
			['87', [id('3')]],
			['412', [id('2'), id('1')]]
		]
	);

	// A box on the live picture looks up the sighting it shows.
	assert.deepEqual(await folder.sighting(id('3')), {
		id: id('3'),
		seen: '2026-10-02T13:00:00',
		crops: 1,
		outlines: [outline],
		reads: [],
		name: '87'
	});

	await folder.unname([id('2')]);
	assert.deepEqual(
		(await folder.overview()).named.map((identity) => identity.ids),
		[[id('3')], [id('1')]]
	);
});

test("a name given by a Yes to the detector's guess is marked so, until it is typed or taken off", async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3']) await sighting(directory, id(digit), '2026-10-01T12:00:00');
	const confirmed = async () =>
		JSON.parse(await readFile(path.join(directory, 'names.json'), 'utf8')).confirmed;

	await folder.name([id('1')], '412');
	await folder.name([id('2'), id('3')], '412', true);
	assert.deepEqual(await confirmed(), [id('2'), id('3')]);

	await folder.name([id('2')], '87');
	await folder.unname([id('3')]);
	assert.deepEqual(await confirmed(), []);
});

test('a sighting has the name an identity provider gave it, until a person names it or takes that name off', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3']) await sighting(directory, id(digit), '2026-10-01T12:00:00');
	await writeFile(
		path.join(directory, 'provided.json'),
		JSON.stringify({
			version: 1,
			names: Object.fromEntries(
				[
					['1', '412'],
					['2', '412'],
					['3', '87']
				].map(([digit, name]) => [id(digit), { name, by: 'agrigate' }])
			)
		})
	);
	const named = async () =>
		(await folder.overview()).named.map((identity) => [identity.name, identity.ids]);
	const unnamed = async () =>
		JSON.parse(await readFile(path.join(directory, 'names.json'), 'utf8')).unnamed;

	assert.deepEqual(await named(), [
		['87', [id('3')]],
		['412', [id('1'), id('2')]]
	]);
	assert.equal((await folder.sighting(id('3')))?.name, '87');

	await folder.name([id('2')], '87');
	await folder.unname([id('1')]);
	assert.deepEqual(await named(), [['87', [id('2'), id('3')]]]);
	assert.deepEqual(await unnamed(), [id('1')]);

	// Its own name taken off again, it has no name: not the provider's either.
	await folder.unname([id('2')]);
	assert.deepEqual(await named(), [['87', [id('3')]]]);
	assert.deepEqual(await unnamed(), [id('1'), id('2')]);
	await folder.name([id('1')], '412');
	assert.deepEqual(await unnamed(), [id('2')]);
});

test("a deleted identity is gone with every sighting under its name, a provider's too", async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3', '4'])
		await sighting(directory, id(digit), `2026-10-0${digit}T12:00:00`);
	await writeFile(
		path.join(directory, 'provided.json'),
		JSON.stringify({
			version: 1,
			names: {
				[id('2')]: { name: '412', by: 'agrigate' },
				[id('4')]: { name: '87', by: 'agrigate' }
			}
		})
	);
	await folder.name([id('1')], '412', true);
	await folder.name([id('3')], '87');

	await folder.remove('412');

	const overview = await folder.overview();
	assert.deepEqual(
		overview.named.map((identity) => [identity.name, identity.ids]),
		[['87', [id('4'), id('3')]]]
	);
	// The detector removes them.
	assert.deepEqual(JSON.parse(await readFile(path.join(directory, 'names.json'), 'utf8')), {
		version: 1,
		names: { [id('3')]: '87' },
		confirmed: [],
		unnamed: [id('2')],
		discarded: [id('2'), id('1')]
	});

	await folder.remove(null);
	assert.deepEqual((await folder.overview()).named, []);
});

test('only existing sightings can be named and only their pictures are served', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await assert.rejects(folder.name([id('1'), id('9')], '412'), SightingMissingError);
	await assert.rejects(readFile(path.join(directory, 'names.json')), { code: 'ENOENT' });
	assert.equal(await folder.sighting(id('9')), null);
	assert.equal(await folder.sighting('../sightings'), null);

	assert.equal(
		folder.picture(id('1'), 'crop-1.jpg'),
		path.join(directory, 'sightings', id('1'), 'crop-1.jpg')
	);
	for (const picture of ['read-ear-tag-picture.jpg', 'read-ear-tag-found.jpg'])
		assert.equal(
			folder.picture(id('1'), picture),
			path.join(directory, 'sightings', id('1'), picture)
		);
	for (const [sightingId, picture] of [
		[id('1'), 'sighting.json'],
		[id('1'), 'reads.json'],
		[id('1'), 'read-ear-tag-1.jpg'],
		[id('1'), 'read-Ear Tag-found.jpg'],
		[id('1'), '../crop-1.jpg'],
		['..', 'crop-1.jpg'],
		[id('1'), 'crop-0.jpg']
	])
		assert.equal(folder.picture(sightingId, picture), null);
});

test('a sighting carries the name a reader read on it once the detector is sure of one', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	const file = path.join(directory, 'sightings', id('1'), 'reads.json');
	const reads = (readers: object) => writeFile(file, JSON.stringify({ version: 1, readers }));

	// Tags were seen, but no number read twice.
	await reads({ 'ear-tag': { name: null, box: null, crops: [] } });
	assert.deepEqual((await folder.sighting(id('1')))?.reads, []);

	// Each reader that is sure of a name is listed under its own.
	await reads({
		'ear-tag': { name: '5359', box: [40, 34, 70, 84], crops: [] },
		collar: { name: null, box: null, crops: [] }
	});
	const read = { reader: 'ear-tag', name: '5359', box: [40, 34, 70, 84] };
	assert.deepEqual((await folder.sighting(id('1')))?.reads, [read]);
});

const { departure, finding } = cowIndividuals().providers;

test('a milking robot is connected and marked in the picture of a camera, which it follows', async (t) => {
	const source = 'rtsp://camera.local/barn';
	const { calls, runtime } = fakeRuntime();
	const { files, store } = await settingsStore(t, runtime);
	const detector = {
		detection: { source: [source] },
		yolo: { model: 'cows-seg.onnx', task: 'segment', tracking: true }
	};
	await writeJson(files.config, { detectors: [detector] });
	await writeJson(files.app, {});
	const agrigate = async () => (await store.read()).config.individuals?.providers?.agrigate;
	const connection = { url: 'http://192.168.1.20:8099', token: '' };
	await assert.rejects(store.saveIdentityProvider(connection), /Turn on identities/);

	// Another provider, which reads the number on a tag, is set beside it and stays.
	const readers = {
		'ear-tag': { finder: 'words.pt', reader: 'reader.onnx', ...readerRules }
	};
	await writeJson(files.config, {
		detectors: [detector],
		individuals: cowIndividuals({ model: 'herd.onnx', providers: { readers } })
	});
	await store.saveIdentityProvider(connection);
	assert.deepEqual(await agrigate(), { url: connection.url, token: null });

	const [camera] = (await store.read()).app.streams;
	const exit: [number, number] = [0.45, 0.4];
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit });
	await store.savePlace({ camera: camera.id, place: 'Robot 2', exit });
	await assert.rejects(
		store.savePlace({ camera: 'removed', place: 'Robot 1', exit }),
		/no longer exists/
	);
	// Changing the connection keeps what is marked.
	await store.saveIdentityProvider({ ...connection, token: 'farm-secret' });
	assert.deepEqual(await agrigate(), {
		url: connection.url,
		token: 'farm-secret',
		exits: { [source]: { 'Robot 1': exit, 'Robot 2': exit } }
	});

	const moved = 'rtsp://camera.local/moved';
	await store.saveCamera({ id: camera.id, source: moved, label: 'Barn' });
	assert.deepEqual((await agrigate())?.exits, { [moved]: { 'Robot 1': exit, 'Robot 2': exit } });
	await store.savePlace({ camera: camera.id, place: 'Robot 2', exit: null });
	assert.deepEqual((await agrigate())?.exits, { [moved]: { 'Robot 1': exit } });
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit: null });
	assert.deepEqual(await agrigate(), { url: connection.url, token: 'farm-secret' });

	// Setting 'auto' starts the detector again even when the setting already holds 'auto', because
	// the detector reads exits.json only as it starts (e.g. after Find again forgets a saved exit).
	calls.length = 0;
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit: 'auto' });
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit: 'auto' });
	assert.deepEqual(calls, ['validate', 'apply', 'apply']);
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit: null });
	assert.deepEqual(await agrigate(), { url: connection.url, token: 'farm-secret' });

	await store.saveIdentityProvider(null);
	assert.equal(await agrigate(), undefined);
	assert.deepEqual((await store.read()).config.individuals?.providers, {
		departure,
		finding,
		readers
	});
});

test('how the naming at a place goes is read as the detector wrote it, and nothing before it did', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.tallies(), {});
	const places = { 'rtsp://camera.local/barn': { 'Robot 1': { left: 8, named: 6 } } };
	await writeJson(path.join(directory, 'places.json'), { version: 1, places });
	assert.deepEqual(await folder.tallies(), places);
});

test('where the detector found a place’s exit is read, and taken out to have it found again', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.exits(), {});
	await folder.forgetExit('rtsp://camera.local/barn', 'Robot 1');
	const counting = found(null, 4);
	const exits = {
		'rtsp://camera.local/barn': { 'Robot 1': found([0.45, 0.4]), 'Robot 2': counting }
	};
	const file = path.join(directory, 'exits.json');
	await writeJson(file, { version: 1, exits });
	assert.deepEqual(await folder.exits(), exits);
	await folder.forgetExit('rtsp://camera.local/barn', 'Robot 1');
	await folder.forgetExit('rtsp://camera.local/other', 'Robot 1');
	assert.deepEqual(JSON.parse(await readFile(file, 'utf8')), {
		version: 1,
		exits: { 'rtsp://camera.local/barn': { 'Robot 2': counting } }
	});

	// It follows a camera to its new address.
	await folder.moveExits('rtsp://camera.local/barn', 'rtsp://192.168.1.41/barn');
	await folder.moveExits('rtsp://camera.local/other', 'rtsp://192.168.1.42/other');
	assert.deepEqual(JSON.parse(await readFile(file, 'utf8')), {
		version: 1,
		exits: { 'rtsp://192.168.1.41/barn': { 'Robot 2': counting } }
	});
});

test('identities are turned on from a preset and follow it, while Agrigate stays the installation’s own', async (t) => {
	const { files, store } = await settingsStore(t);
	await writeJson(files.config, { detectors: [] });
	await writeJson(files.app, {});
	const model = (version: number) => `https://models.example.test/herd-${version}.onnx`;
	const cow = identityFromFile('cow.json', { individuals: cowIndividuals({ model: model(1) }) });
	await store.saveIdentity(cow);
	let saved = await store.read();
	assert.deepEqual(saved.config.individuals, cow.individuals);
	assert.deepEqual(saved.app.identity, {
		preset: 'cow',
		presetVersion: identityVersion(cow.individuals)
	});

	// Connecting Agrigate is not a change to what the preset set.
	await store.saveIdentityProvider({ url: 'http://192.168.1.20:8099', token: '' });
	const agrigate = { url: 'http://192.168.1.20:8099', token: null };
	assert.equal(newerIdentity(await store.read(), [cow]), undefined);

	// A newer file names another model and has a reader too.
	const readers = {
		'ear-tag': { finder: 'words.pt', reader: 'reader.onnx', ...readerRules }
	};
	const newer = identityFromFile('cow.json', {
		individuals: cowIndividuals({ model: model(2), providers: { readers } })
	});
	assert.equal(newerIdentity(await store.read(), [newer]), newer);
	assert.equal(await store.followIdentity(newer), true);
	saved = await store.read();
	assert.deepEqual(saved.config.individuals, {
		...newer.individuals,
		providers: { departure, finding, readers, agrigate }
	});
	assert.equal(saved.app.identity?.presetVersion, identityVersion(newer.individuals));
	assert.equal(await store.followIdentity(newer), false);

	// With updating switched off they keep the settings they have, by themselves and when saved.
	const newest = identityFromFile('cow.json', { individuals: cowIndividuals({ model: model(3) }) });
	await store.saveIdentity(newest, undefined, false);
	saved = await store.read();
	assert.equal(saved.config.individuals?.model, model(2));
	assert.equal(saved.app.identity?.autoUpdate, false);
	assert.equal(newerIdentity(saved, [newest]), undefined);
	assert.equal(await store.followIdentity(newest), false);
	await store.saveIdentity(newer);
	assert.equal('autoUpdate' in (await store.read()).app.identity!, false);

	// Settings changed in config.json are the installation's own: no preset updates them.
	await writeJson(files.config, {
		...saved.config,
		individuals: { ...saved.config.individuals, precision: 0.95 }
	});
	saved = await store.read();
	assert.equal(saved.app.identity, undefined);
	assert.equal(newerIdentity(saved, [cow]), undefined);

	await store.saveIdentity(null);
	assert.equal((await store.read()).config.individuals, undefined);
});

test('an identity that brings its detector is turned on for the cameras a person chooses', async (t) => {
	const { files, store } = await settingsStore(t);
	await writeJson(files.config, { detectors: [] });
	await writeJson(files.app, {});
	const both = ['rtsp://camera.local/barn', 'rtsp://camera.local/yard'];
	const barn = await store.saveCamera({ source: both[0], label: 'Barn' });
	await store.saveCamera({ source: both[1], label: 'Yard' });
	const follows = (model: string) => ({ yolo: { model, task: 'segment', tracking: true } });
	const individuals = cowIndividuals();
	const cow = identityFromFile('cow.json', { individuals, detector: follows('yolo26m-seg.pt') });
	const detectors = async () => {
		const { config, app } = await store.read();
		return config.detectors.map((detector, index) => [
			app.detectors[index].label,
			detector.yolo?.model,
			detector.detection.source
		]);
	};

	await assert.rejects(store.saveIdentity(cow), /Choose at least one camera/);
	await store.saveIdentity(cow, { source: [both[0]] });
	assert.deepEqual(await detectors(), [['Cow', 'yolo26m-seg.pt', ['rtsp://camera.local/barn']]]);
	let saved = await store.read();
	assert.deepEqual(saved.app.identity, {
		preset: 'cow',
		presetVersion: identityVersion(cow.individuals, cow.detector),
		detector: 'Cow'
	});
	assert.equal(newerIdentity(saved, [cow]), undefined);

	const connection = { url: 'http://192.168.1.20:8099', token: '' };
	const exit: [number, number] = [0.45, 0.4];
	await store.saveIdentityProvider(connection);
	await store.savePlace({ camera: barn.id, place: 'Robot 1', exit });

	// Another camera, and then another preset with a lighter model: the detector stays where it is.
	await store.saveIdentity(cow, { source: [...both, 'rtsp://unknown'] });
	const light = identityFromFile('cow.low-power.json', {
		individuals,
		detector: follows('yolo26s-seg.pt')
	});
	assert.equal(light.name, 'Cow Low Power');
	await store.saveIdentity(light);
	assert.deepEqual(await detectors(), [['Cow Low Power', 'yolo26s-seg.pt', both]]);
	assert.equal((await store.read()).app.identity?.preset, 'cow.low-power');

	// It is the identities' own: changed with them, and gone only with them.
	const [detector] = (await store.read()).config.detectors;
	const renamed = { original: 'Cow Low Power', meta: { label: 'Cows' }, detector };
	await assert.rejects(store.saveDetector(renamed), /under Identities/);
	await assert.rejects(store.deleteDetector('Cow Low Power'), /Turn identities off/);

	// Turning off removes it, and keeps the connection and what is marked for the next time.
	await store.saveIdentity(null);
	saved = await store.read();
	assert.deepEqual(
		[saved.config.detectors, saved.config.individuals, saved.app.identity],
		[[], undefined, undefined]
	);
	const moved = 'rtsp://camera.local/moved';
	await store.saveCamera({ id: barn.id, source: moved, label: 'Barn' });
	const areas: Watched['areas'] = {
		[moved]: [
			[0.1, 0.2],
			[0.4, 0.2],
			[0.4, 0.9]
		]
	};
	await store.saveIdentity(cow, { source: [moved], areas });
	saved = await store.read();
	assert.deepEqual(saved.config.detectors[0].detection, {
		source: [moved],
		areas
	});
	assert.deepEqual(saved.config.individuals?.providers?.agrigate, {
		url: connection.url,
		token: null,
		exits: { [moved]: { 'Robot 1': exit } }
	});
	assert.equal(saved.app.agrigate, undefined);
	assert.deepEqual(await detectors(), [['Cow', 'yolo26m-seg.pt', [moved]]]);

	// Without the only camera they were followed on, identities are off.
	await store.removeCamera(barn.id);
	saved = await store.read();
	assert.deepEqual(
		[saved.config.detectors, saved.config.individuals, saved.app.identity],
		[[], undefined, undefined]
	);
});

test('the readers read the cameras a person switches on, and keep them as the preset and the cameras change', async (t) => {
	const { files, store } = await settingsStore(t);
	await writeJson(files.config, { detectors: [] });
	await writeJson(files.app, {});
	const both = ['rtsp://camera.local/barn', 'rtsp://camera.local/yard'];
	const barn = await store.saveCamera({ source: both[0], label: 'Barn' });
	const yard = await store.saveCamera({ source: both[1], label: 'Yard' });
	const detector = { yolo: { model: 'yolo26m-seg.pt', task: 'segment', tracking: true } };
	const reading = (finder: string) =>
		identityFromFile('cow.json', {
			individuals: cowIndividuals({
				providers: {
					readers: { 'ear-tag': { finder, reader: 'reader.onnx', ...readerRules, cameras: [] } }
				}
			}),
			detector
		});
	const cow = reading('words.pt');
	const cameras = async () => {
		const saved = await store.read();
		return [
			readerCameras(saved),
			saved.config.individuals?.providers?.readers?.['ear-tag'].cameras
		];
	};

	// Without a reader there is nothing to switch on.
	const plain = identityFromFile('cow.json', { individuals: cowIndividuals(), detector });
	await store.saveIdentity(plain, { source: both });
	assert.equal(readerCameras(await store.read()), null);
	await assert.rejects(store.saveReaderCameras([barn.id]), /has no reader/);

	// The preset's reader reads no camera until one is switched on, which is not a change to it.
	await store.saveIdentity(cow, { source: both });
	assert.deepEqual(await cameras(), [[], []]);
	await store.saveReaderCameras([yard.id]);
	assert.deepEqual(await cameras(), [[both[1]], [both[1]]]);
	assert.equal(newerIdentity(await store.read(), [cow]), undefined);
	await assert.rejects(store.saveReaderCameras(['gone']), /no longer exists/);

	// A newer preset and a camera's new address leave the choice as it is.
	const newer = reading('finer-words.pt');
	assert.equal(await store.followIdentity(newer), true);
	const moved = 'rtsp://192.168.1.41/yard';
	await store.saveCamera({ id: yard.id, source: moved, label: 'Yard' });
	const saved = await store.read();
	assert.equal(saved.config.individuals?.providers?.readers?.['ear-tag'].finder, 'finer-words.pt');
	assert.deepEqual(await cameras(), [[moved], [moved]]);

	// So do settings this version cannot read, which take the preset's again.
	await writeJson(files.config, {
		...saved.config,
		individuals: { ...saved.config.individuals, compared_max: 10 }
	});
	assert.equal(await store.refitIdentity(async () => [newer]), true);
	assert.deepEqual(await store.read(), saved);

	// Only cameras the individuals are followed on are read, and one that is gone is forgotten.
	await store.saveReaderCameras([barn.id, yard.id]);
	await store.saveIdentity(newer, { source: [both[0]] });
	assert.deepEqual(await cameras(), [[both[0]], [both[0], moved]]);
	await store.removeCamera(yard.id);
	assert.deepEqual(await cameras(), [[both[0]], [both[0]]]);
	await store.saveReaderCameras([]);
	assert.deepEqual(await cameras(), [[], []]);
});

test('identities that follow a preset take its settings again when this version cannot read the saved ones', async (t) => {
	const { directory, files, store } = await settingsStore(t);
	await writeJson(files.config, { detectors: [] });
	await writeJson(files.app, {});
	const source = 'rtsp://camera.local/barn';
	const barn = await store.saveCamera({ source, label: 'Barn' });
	const cow = identityFromFile('cow.json', {
		individuals: cowIndividuals(),
		detector: { yolo: { model: 'yolo26m-seg.pt', task: 'segment', tracking: true } }
	});
	await store.saveIdentity(cow, { source: [source] });
	await store.saveIdentityProvider({ url: 'http://192.168.1.20:8099', token: '' });
	await store.savePlace({ camera: barn.id, place: 'Robot 1', exit: [0.45, 0.4] });
	const fitting = await store.read();
	assert.equal(await store.refitIdentity(async () => [cow]), false);

	// As a version before this one saved them: a number it did not know, and one it had.
	const { pictures, ...individuals } = fitting.config.individuals!;
	const older = {
		...fitting.config,
		individuals: {
			...individuals,
			pictures: { ...pictures, alike_max: undefined },
			compared_max: 10
		}
	};
	await writeJson(files.config, older);
	await assert.rejects(store.read(), /Invalid detector configuration/);
	assert.equal(await store.refitIdentity(async () => []), false);
	await assert.rejects(store.read(), /Invalid detector configuration/);

	assert.equal(await store.refitIdentity(async () => [cow]), true);
	assert.deepEqual(await store.read(), fitting);
	const kept = (await readdir(directory)).find((name) => /^config\.json\..*\.invalid$/.test(name));
	assert.equal(
		JSON.parse(await readFile(path.join(directory, kept!), 'utf8')).individuals.compared_max,
		10
	);

	// Settings of the installation's own follow no preset, and stay as they are.
	await writeJson(files.app, { ...fitting.app, identity: undefined });
	await writeJson(files.config, older);
	assert.equal(await store.refitIdentity(async () => [cow]), false);
	await assert.rejects(store.read(), /Invalid detector configuration/);
});

test("Agrigate's places are listed with what they are and who was there last, or it is said why not", async (t) => {
	const requests: { url: string; init: RequestInit }[] = [];
	const robot = { id: '10.4.1.102', name: 'Robot 2', kind: 'milkingRobot' };
	const animal = { number: '73', name: 'JANNA 4', since: 1795437955042 };
	let answer: () => Response = () =>
		Response.json({
			places: [
				{ ...robot, driver: 'astronaut', connected: true, animal },
				{ ...robot, name: 'Robot 3', connected: false }
			]
		});
	t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
		requests.push({ url, init });
		return answer();
	});
	const places = [
		{
			name: 'Robot 2',
			kind: 'milkingRobot',
			driver: 'astronaut',
			connected: true,
			last: { name: '73', at: animal.since }
		},
		{ name: 'Robot 3', kind: 'milkingRobot', driver: null, connected: false, last: null }
	];
	assert.deepEqual(
		await agrigatePlaces({ url: 'http://farm.local:8099/', token: 'secret' }),
		places
	);
	assert.equal(requests[0].url, 'http://farm.local:8099/api/identity/places');
	assert.deepEqual(requests[0].init.headers, { Authorization: 'Bearer secret' });

	assert.deepEqual(await agrigatePlaces({}), places);
	assert.equal(requests[1].url, 'http://localhost:8099/api/identity/places');
	assert.deepEqual(requests[1].init.headers, {});

	answer = () => Response.json({ error: 'unauthorized' }, { status: 401 });
	assert.equal(await agrigatePlaces({}), 'token');
	for (const other of [
		() => new Response('Not found', { status: 404 }),
		() => {
			throw new TypeError('fetch failed');
		}
	]) {
		answer = other;
		assert.equal(await agrigatePlaces({}), 'unreachable');
	}
});

test('a farm service on the network is found by its server name, also when it asks for a token', async (t) => {
	const farm = (status: number) =>
		server(t, (_request, response) => {
			response.setHeader('Server', 'agrigate-farm Python/3.12.3');
			response.writeHead(status).end('{}');
		});
	const port = (address: string) => Number(new URL(address).port);
	const open = port(await farm(200));
	const guarded = port(await farm(401));
	const other = port(
		await server(t, (_request, response) => response.end('<html>A printer</html>'))
	);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], open), [
		{ url: `http://127.0.0.1:${open}`, token: false }
	]);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], guarded), [
		{ url: `http://127.0.0.1:${guarded}`, token: true }
	]);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], other), []);
	assert.deepEqual(await findAgrigate(['127.0.0.1'], 1), []);
});

test('each address is asked once when two connections share a network, and this computer only as localhost', (t) => {
	const connection = (address: string) => [{ address, family: 'IPv4', internal: false }];
	t.mock.method(os, 'networkInterfaces', () => ({
		ethernet: connection('192.168.1.5'),
		wifi: connection('192.168.1.6')
	}));
	const hosts = hostsToAsk();
	assert.equal(hosts[0], 'localhost');
	assert.equal(hosts.length, 253);
	assert.equal(new Set(hosts).size, 253);
	assert.ok(!hosts.includes('192.168.1.5') && !hosts.includes('192.168.1.6'));
});

test('the named sightings are exported with their names and manifest', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	const request = new Request('http://localhost/identities/export');
	assert.equal((await exportIdentities(folder, request)).status, 404);

	for (const digit of ['1', '2', '4']) await sighting(directory, id(digit), '2026-10-01T12:00:00');
	await sighting(directory, id('3'), '2026-10-01T12:00:00');
	// One a provider named at a place, one of a track a person named, and one whose tag was read.
	const given = {
		[id('1')]: { name: '412', by: 'agrigate' },
		[id('2')]: { name: '412', by: 'person' },
		[id('3')]: { name: '87', by: 'ear-tag' }
	};
	await writeFile(
		path.join(directory, 'provided.json'),
		JSON.stringify({ version: 1, names: given })
	);
	assert.deepEqual(
		(await folder.named()).map((one) => [one.id, one.name, one.source, one.camera]),
		[
			[id('1'), '412', 'agrigate', 'c'.repeat(12)],
			[id('2'), '412', 'person', 'c'.repeat(12)],
			[id('3'), '87', 'ear-tag', 'c'.repeat(12)]
		]
	);

	const response = await exportIdentities(folder, request);
	const files = unzipSync(new Uint8Array(await response.arrayBuffer()));
	const manifest = JSON.parse(new TextDecoder().decode(files['manifest.json']));
	assert.equal('installation_id' in manifest, false);
	assert.equal('parts' in manifest, false);
	assert.equal('part' in manifest, false);
	assert.match(
		response.headers.get('content-disposition')!,
		/filename="AI-Detector-identities-\d{4}-\d\d-\d\d\.zip"/
	);
	assert.deepEqual(Object.keys(files).sort(), [
		'manifest.json',
		`photos/${id('1')}/crop-1.jpg`,
		`photos/${id('2')}/crop-1.jpg`,
		`photos/${id('3')}/crop-1.jpg`
	]);
	const [first, second, third] = manifest.photos;
	assert.deepEqual(first, {
		key: `${id('1')}-1`,
		individual: '412',
		label: 'cow',
		t: new Date('2026-10-01T12:00:00').getTime() / 1000,
		camera: 'c'.repeat(12),
		track: 1,
		source: 'agrigate',
		confirmed: false,
		monochrome: null,
		visit: id('1'),
		file: `photos/${id('1')}/crop-1.jpg`,
		// The SHA-256 of the picture, by which a receiver leaves out one it already has.
		sha256: createHash('sha256').update('picture').digest('hex'),
		outline
	});
	assert.equal(second.individual, '412');
	assert.equal(third.individual, '87');
	assert.deepEqual([second.source, third.source], ['person', 'ear-tag']);
	assert.deepEqual(manifest.individuals, ['412', '87']);
	assert.equal(await readJson(path.join(directory, 'sharing.json')), null);
});

test('who is seen is read as the detector wrote it, and nothing before it did', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	const nothing = { version: 1, threshold: null, gray: null, cameras: {}, last: {}, suspects: [] };
	assert.deepEqual(await folder.seen(), nothing);
	const snapshot = {
		threshold: 0.24,
		gray: { threshold: 0.28 },
		cameras: { aaaaaaaaaaaa: { updated: '2026-12-06T09:30:00', names: ['15'], unnamed: 2 } },
		last: { '15': { camera: 'aaaaaaaaaaaa', seen: '2026-12-06T09:30:00' } }
	};
	await writeJson(path.join(directory, 'seen.json'), snapshot);
	assert.deepEqual(await folder.seen(), { ...nothing, ...snapshot });
});

test('identityInput ignores any custom model field', () => {
	const parsed = v.safeParse(identityInput, { id: 'cow', model: 'https://example.com/cow.onnx' });
	assert.equal(parsed.success, true);
	if (parsed.success) assert.equal('model' in parsed.output, false);
});

test('a doubted name is asked about and left out of an export until a person looked at it', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3']) await sighting(directory, id(digit), '2026-12-06T08:00:00');
	await writeJson(path.join(directory, 'provided.json'), {
		version: 1,
		names: {
			[id('1')]: { name: '45', by: 'agrigate' },
			[id('2')]: { name: '67', by: 'agrigate' },
			[id('3')]: { name: '89', by: 'agrigate' }
		}
	});
	const suspects = [
		{ id: id('1'), given: '45', suggested: '89' },
		{ id: id('2'), given: '67', suggested: '89' },
		{ id: id('9'), given: '12', suggested: '89' }
	];
	await writeJson(path.join(directory, 'seen.json'), { version: 1, suspects });
	const asked = async () =>
		(await folder.suspects(suspects)).map((one) => [one.sighting.id, one.given, one.suggested]);
	assert.deepEqual(await asked(), [
		[id('1'), '45', '89'],
		[id('2'), '67', '89']
	]);
	assert.deepEqual(
		(await folder.named()).map((item) => item.id),
		[id('3')]
	);

	// It is settled at once, before the detector writes its file again.
	await folder.name([id('1')], '89');
	await folder.name([id('2')], '67', true);
	assert.deepEqual(await asked(), []);
	assert.deepEqual(
		(await folder.named()).map((item) => [item.id, item.name, item.source, item.confirmed]).sort(),
		[
			[id('1'), '89', 'person', false],
			[id('2'), '67', 'person', true],
			[id('3'), '89', 'agrigate', false]
		]
	);
});

test('sightingCounts counts existing named and unnamed sighting folders while ignoring stale IDs and pending', async (t) => {
	const directory = await temporaryDirectory(t, 'ai-individuals-counts-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.sightingCounts(), { named: 0, other: 0 });
	await sighting(directory, id('1'), '2026-12-06T08:00:00');
	await sighting(directory, id('2'), '2026-12-06T09:00:00');
	await sighting(directory, id('3'), '2026-12-06T10:00:00');
	await mkdir(path.join(directory, 'sightings', '.pending'), { recursive: true });
	await folder.name([id('1')], 'Bella');
	await writeJson(path.join(directory, 'provided.json'), {
		version: 1,
		names: {
			[id('2')]: { name: 'Clara', by: 'agrigate' },
			[id('9')]: { name: 'Ghost', by: 'agrigate' }
		}
	});
	assert.deepEqual(await folder.sightingCounts(), { named: 2, other: 1 });
});

test('nameLookup distinguishes assigned names, present unnamed sightings, discarded sightings, and missing folders', async (t) => {
	const directory = await temporaryDirectory(t, 'ai-individuals-lookup-');
	const folder = new IndividualsFolder(directory);
	await sighting(directory, id('1'), '2026-12-06T08:00:00');
	await sighting(directory, id('2'), '2026-12-06T09:00:00');
	await sighting(directory, id('3'), '2026-12-06T10:00:00');
	await folder.name([id('1')], 'Bella');
	await folder.name([id('2')], 'Deleted');
	await folder.remove('Deleted');
	const lookup = await folder.nameLookup();
	assert.equal(lookup(id('1')), 'Bella');
	assert.equal(lookup(id('2')), null);
	assert.equal(lookup(id('3')), undefined);
	assert.equal(lookup(id('4')), null);
});

test('switching to an identity preset without place rules parks Agrigate in app.json and restores it on return', async (t) => {
	const { files, store } = await settingsStore(t);
	const source = 'rtsp://camera.local/barn';
	await writeJson(files.config, {
		detectors: [
			{
				detection: { source: [source] },
				yolo: { model: 'yolo26l-seg.pt', task: 'segment', tracking: true }
			}
		]
	});
	await writeJson(files.app, { streams: [{ id: 'cam-1', source, label: 'Camera 1' }] });
	const withPlaces = cowIndividuals();
	const withoutPlaces = { ...withPlaces, labels: ['dog'] };
	delete withoutPlaces.providers;
	const cow = identityFromFile('cow.json', { individuals: withPlaces });
	const dog = identityFromFile('dog.json', { individuals: withoutPlaces });
	const connection = { url: 'http://192.168.1.20:8099', token: 'secret' };

	await store.saveIdentity(cow);
	await store.saveIdentityProvider(connection);
	await store.savePlace({ camera: 'cam-1', place: 'Gate 1', exit: [0.4, 0.5] });

	await store.saveIdentity(dog);
	let saved = await store.read();
	assert.equal(saved.config.individuals?.providers?.agrigate, undefined);
	assert.equal(saved.config.individuals?.providers, undefined);
	assert.deepEqual(saved.app.agrigate?.url, connection.url);
	assert.deepEqual(saved.app.agrigate?.exits?.[source]?.['Gate 1'], [0.4, 0.5]);
	await assert.rejects(store.saveIdentityProvider(connection), /names nobody at places/);

	await store.saveIdentity(cow);
	saved = await store.read();
	assert.equal(saved.app.agrigate, undefined);
	assert.equal(saved.config.individuals?.providers?.agrigate?.url, connection.url);
	assert.deepEqual(
		saved.config.individuals?.providers?.agrigate?.exits?.[source]?.['Gate 1'],
		[0.4, 0.5]
	);
});

test('savePlace stores auto to whitelist a camera, moves it with the camera address, and clears it with null', async (t) => {
	const { files, store } = await settingsStore(t);
	const source = 'rtsp://camera.local/cam-1';
	const renamed = 'rtsp://camera.local/cam-1-new';
	await writeJson(files.config, {
		detectors: [
			{
				detection: { source: [source] },
				yolo: { model: 'yolo26l-seg.pt', task: 'segment', tracking: true }
			}
		],
		individuals: {
			...cowIndividuals(),
			providers: {
				...cowIndividuals().providers,
				agrigate: {
					url: 'http://192.168.1.20:8099'
				}
			}
		}
	});
	await writeJson(files.app, { streams: [{ id: 'cam-1', source, label: 'Camera 1' }] });
	assert.equal(
		v.safeParse(placeInput, { camera: 'cam-1', place: 'Robot 2', exit: 'auto' }).success,
		true
	);
	for (const invalid of [false, true, 'Auto']) {
		assert.equal(
			v.safeParse(placeInput, { camera: 'cam-1', place: 'Robot 2', exit: invalid }).success,
			false
		);
	}

	await store.savePlace({ camera: 'cam-1', place: 'Robot 2', exit: 'auto' });
	let saved = await store.read();
	assert.equal(saved.config.individuals?.providers?.agrigate?.exits?.[source]?.['Robot 2'], 'auto');

	await store.saveCamera({ id: 'cam-1', source: renamed, label: 'Camera 1' });
	saved = await store.read();
	assert.equal(saved.config.individuals?.providers?.agrigate?.exits?.[source], undefined);
	assert.equal(
		saved.config.individuals?.providers?.agrigate?.exits?.[renamed]?.['Robot 2'],
		'auto'
	);

	await store.savePlace({ camera: 'cam-1', place: 'Robot 2', exit: null });
	saved = await store.read();
	assert.equal(saved.config.individuals?.providers?.agrigate?.exits, undefined);
});

test('a place goes by what is set on each camera, not by what was kept of it before', () => {
	const [first, second] = ['rtsp://camera.local/cam-1', 'rtsp://camera.local/cam-2'];
	const robot = { kind: 'milkingRobot', driver: 'astronaut', connected: true, last: null };
	const tally = { left: 10, named: 9 };
	const places = providerPlaces(
		[
			{ name: 'Robot 1', ...robot },
			{ name: 'Robot 2', ...robot }
		],
		[
			{ id: 'cam-1', source: first },
			{ id: 'cam-2', source: second }
		],
		{
			[first]: { 'Robot 1': [0.4, 0.5], 'Robot 2': 'auto' },
			[second]: { 'Robot 2': 'auto', Gone: 'auto' }
		},
		{
			[first]: { 'Robot 2': found([0.6, 0.3]) },
			[second]: { 'Robot 1': found([0.5, 0.5]), 'Robot 2': found(null, 4) }
		},
		{ [first]: { 'Robot 1': tally }, [second]: { 'Robot 1': tally } }
	);
	const looking = { exit: null, marked: false, tally: null };
	assert.deepEqual(places, [
		{
			name: 'Robot 1',
			...robot,
			cameras: { 'cam-1': { exit: [0.4, 0.5], marked: true, counted: 0, tally } }
		},
		{
			name: 'Robot 2',
			...robot,
			cameras: {
				'cam-1': { exit: [0.6, 0.3], marked: false, counted: 0, tally: null },
				'cam-2': { ...looking, counted: 4 }
			}
		},
		// One the provider no longer knows is listed as long as it is set.
		{
			name: 'Gone',
			kind: null,
			driver: null,
			connected: false,
			last: null,
			cameras: { 'cam-2': { ...looking, counted: 0 } }
		}
	]);
});

test('it is said on which pictures alerts only suggest names', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	const waiting = async (threshold: number | null, gray: { threshold: number | null } | null) =>
		suggestsOnly(await folder.overview(), { threshold, gray });
	assert.equal(await waiting(null, null), null);

	// Named in infrared light alone, by day there is nobody to name.
	const dark = path.join(directory, 'sightings', id('1'), 'sighting.json');
	await sighting(directory, id('1'), '2026-10-01T22:00:00');
	await writeJson(dark, { ...(await readJson<object>(dark)), monochrome: true });
	await folder.name([id('1')], '412');
	assert.equal(await waiting(null, null), 'always');
	assert.equal(await waiting(null, { threshold: null }), 'always');
	assert.equal(await waiting(null, { threshold: 0.3 }), null);

	await sighting(directory, id('2'), '2026-10-02T10:00:00');
	await folder.name([id('2')], '233');
	assert.equal(await waiting(null, { threshold: 0.3 }), 'day');
	assert.equal(await waiting(0.4, { threshold: null }), 'night');
	assert.equal(await waiting(0.4, { threshold: 0.3 }), null);
	assert.equal(await waiting(0.4, null), null);
});
