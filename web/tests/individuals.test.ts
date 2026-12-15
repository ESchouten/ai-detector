import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';
import { unzipSync } from 'fflate';
import * as v from 'valibot';
import {
	buildProviderPlaces,
	identityInput,
	placeCameraMode,
	placeInput
} from '../src/lib/individuals.ts';
import { agrigateHerd, agrigatePlaces } from '../src/lib/server/agrigate.ts';
import {
	identityVersion,
	newerIdentity,
	type Watched
} from '../src/lib/server/configuration/followed-presets.ts';
import { identityFromFile } from '../src/lib/server/configuration/preset-files.ts';
import { exportIdentities } from '../src/lib/server/identities-export.ts';
import {
	IdentityProtectedError,
	IndividualsFolder,
	SightingMissingError
} from '../src/lib/server/individuals-folder.ts';
import { readJson, writeJson } from '../src/lib/server/json-file.ts';
import {
	cowIndividuals,
	fakeRuntime,
	readerRules,
	settingsStore
} from './support/configuration.ts';
import { temporaryDirectory } from './support/files.ts';

const id = (digit: string) => digit.repeat(32);

/** The outline of its one picture, as a segmentation model gave it. */
const outline: [number, number][] = [
	[1, 2],
	[30, 2],
	[30, 40]
];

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

test('overview starts empty and lists named individuals newest sighting first', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.overview(), {
		unnamed: 0,
		named: [],
		namedDays: 0,
		hasColour: false
	});

	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await sighting(directory, id('2'), '2026-10-01T12:05:00');
	await sighting(directory, id('3'), '2026-10-02T08:00:00');
	await folder.name([id('3')], '233');

	const overview = await folder.overview();
	assert.equal(overview.unnamed, 2);
	assert.deepEqual(overview.named, [
		{
			name: '233',
			ids: [id('3')],
			shown: [
				{ id: id('3'), seen: '2026-10-02T08:00:00', crops: 1, outlines: [outline], reads: [] }
			],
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
	assert.deepEqual(await folder.sightingNames(), { [id('1')]: 'Bella', [id('2')]: 'Bella' });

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

test('rename updates manual identities, fixes casing, merges into existing names and blocks provider names', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3', '4'])
		await sighting(directory, id(digit), `2026-10-0${digit}T12:00:00`);
	await writeJson(path.join(directory, 'provided.json'), {
		version: 1,
		names: {
			[id('3')]: { name: '412', by: 'agrigate' },
			[id('4')]: { name: '99', by: 'agrigate' }
		}
	});
	await folder.name([id('1')], 'bella', true);
	await folder.name([id('2')], 'rosie');
	// Overriding a mislabelled provider sighting to a manual name does not lock that manual name.
	await folder.name([id('4')], 'bella');

	const before = new Map((await folder.overview()).named.map((item) => [item.name, item.provided]));
	assert.deepEqual(
		before,
		new Map([
			['412', true],
			['bella', false],
			['rosie', false]
		])
	);

	// Recasing a lone manual identity is allowed.
	assert.equal(await folder.rename('bella', 'Bella'), 'Bella');
	const afterRecase = JSON.parse(await readFile(path.join(directory, 'names.json'), 'utf8'));
	assert.deepEqual(afterRecase.confirmed, [id('1')]);
	assert.equal(afterRecase.names[id('1')], 'Bella');
	assert.equal(afterRecase.names[id('4')], 'Bella');

	// Merging into another identity adopts its existing spelling, including provider names.
	assert.equal(await folder.rename('Bella', 'ROSIE'), 'rosie');
	assert.equal(await folder.rename('rosie', '412'), '412');
	assert.deepEqual(await folder.nameList(), ['412']);

	// Provider-named identities stay locked even after a person explicitly saves the same name.
	await folder.name([id('3')], '412');
	await assert.rejects(folder.rename('412', '500'), IdentityProtectedError);
	await assert.rejects(folder.rename('missing', '500'), SightingMissingError);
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
	assert.equal(overview.namedDays, 2);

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
	assert.equal((await folder.overview()).unnamed, 1);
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
	assert.equal((await folder.overview()).unnamed, 1);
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
	// Not to name again either: the detector removes them.
	assert.equal(overview.unnamed, 0);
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
	await folder.name([id('1')], '5359');
	const [identity] = (await folder.overview()).named;
	assert.deepEqual(identity.shown[0].reads, [read]);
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
		'ear-tag': { finder: 'finder.onnx', lines: 'lines.onnx', reader: 'reader.onnx', ...readerRules }
	};
	await writeJson(files.config, {
		detectors: [detector],
		individuals: cowIndividuals({ model: 'herd.onnx', providers: { readers } })
	});
	await store.saveIdentityProvider(connection);
	assert.deepEqual(await agrigate(), { url: connection.url, token: null });
	// The reader reads the herd's numbers then, so a tag and a robot give a cow one name.
	assert.equal((await store.read()).config.individuals?.providers?.readers?.['ear-tag'].herd, true);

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
	assert.deepEqual(await folder.foundExits(), {});
	await folder.forgetExit('rtsp://camera.local/barn', 'Robot 1');
	const counting = { exit: null, windows: 4, hits: [0, 4] };
	const exits = {
		'rtsp://camera.local/barn': {
			'Robot 1': { exit: [0.45, 0.4], windows: 12 },
			'Robot 2': counting
		}
	};
	const file = path.join(directory, 'exits.json');
	await writeJson(file, { version: 1, exits });
	// One that is still being counted is not found yet.
	assert.deepEqual(await folder.foundExits(), {
		'rtsp://camera.local/barn': { 'Robot 1': [0.45, 0.4] }
	});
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
		'ear-tag': { finder: 'finder.onnx', lines: 'lines.onnx', reader: 'reader.onnx', ...readerRules }
	};
	const newer = identityFromFile('cow.json', {
		individuals: cowIndividuals({ model: model(2), providers: { readers } })
	});
	assert.equal(newerIdentity(await store.read(), [newer]), newer);
	assert.equal(await store.followIdentity(newer), true);
	saved = await store.read();
	assert.deepEqual(saved.config.individuals, {
		...newer.individuals,
		providers: {
			departure,
			finding,
			readers: { 'ear-tag': { ...readers['ear-tag'], herd: true } },
			agrigate
		}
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

test('seen snapshot and exit-finder progress default empty and read detector files', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.seen(), {
		threshold: null,
		gray: null,
		cameras: {},
		last: {},
		suspects: [],
		quarantined: []
	});
	assert.deepEqual(await folder.findingProgress(), {});

	const snapshot = {
		version: 1,
		threshold: 0.24,
		cameras: {
			aaaaaaaaaaaa: {
				updated: '2026-12-06T09:30:00',
				individuals: [
					{
						name: '15',
						sighting: id('1'),
						since: '2026-12-06T09:29:00',
						seen: '2026-12-06T09:30:00'
					}
				],
				unnamed: 2
			}
		},
		last: {
			'15': { camera: 'aaaaaaaaaaaa', seen: '2026-12-06T09:30:00', sighting: id('1') }
		}
	};
	await writeJson(path.join(directory, 'seen.json'), snapshot);
	assert.deepEqual(await folder.seen(), {
		threshold: 0.24,
		gray: null,
		cameras: snapshot.cameras,
		last: snapshot.last,
		suspects: [],
		quarantined: []
	});

	await writeJson(path.join(directory, 'seen.json'), { ...snapshot, gray: { threshold: 0.28 } });
	assert.deepEqual((await folder.seen()).gray, { threshold: 0.28 });

	await writeJson(path.join(directory, 'exits.json'), {
		version: 1,
		exits: {
			'rtsp://cam1/stream': {
				'Robot 1': { exit: null, windows: 7 },
				'Robot 2': { exit: [0.5, 0.4], windows: 12 },
				'Robot 3': { exit: null, windows: 0 }
			}
		}
	});
	assert.deepEqual(await folder.findingProgress(), {
		'rtsp://cam1/stream': { 'Robot 1': 7 }
	});
});

test('identityInput ignores any custom model field', () => {
	const parsed = v.safeParse(identityInput, { id: 'cow', model: 'https://example.com/cow.onnx' });
	assert.equal(parsed.success, true);
	if (parsed.success) assert.equal('model' in parsed.output, false);
});

test('pendingSuspects enriches unresolved provider suspects and filters resolved ones', async (t) => {
	const { isSeenFresh } = await import('../src/lib/individuals.ts');
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	await sighting(directory, id('1'), '2026-12-06T08:00:00');
	await sighting(directory, id('2'), '2026-12-06T09:00:00');
	await sighting(directory, id('3'), '2026-12-06T10:00:00');
	await writeJson(path.join(directory, 'provided.json'), {
		version: 1,
		names: {
			[id('1')]: { name: '45', by: 'agrigate' },
			[id('2')]: { name: '89', by: 'agrigate' },
			[id('3')]: { name: '89', by: 'agrigate' }
		}
	});
	const raw = [
		{ id: id('1'), given: '45', suggested: '89', quarantined: true },
		{ id: id('9'), given: '12', suggested: '89', quarantined: false }
	];
	const pending = await folder.pendingSuspects(raw);
	assert.equal(pending.length, 1);
	assert.equal(pending[0].sighting.id, id('1'));
	assert.equal(pending[0].reference?.id, id('3'));
	assert.equal(pending[0].quarantined, true);

	// Confirming or unnaming immediately removes it before the detector rewrites seen.json.
	await folder.name([id('1')], '89');
	assert.deepEqual(await folder.pendingSuspects(raw), []);

	// Freshness window is 2 minutes.
	const base = Date.parse('2026-12-06T10:00:00Z');
	assert.equal(isSeenFresh(null, base), false);
	assert.equal(isSeenFresh('not-a-date', base), false);
	assert.equal(isSeenFresh('2026-12-06T09:58:01Z', base), true);
	assert.equal(isSeenFresh('2026-12-06T09:57:59Z', base), false);
});

test('named excludes uncapped quarantined and pending suspect provider sightings until reviewed', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	const overflowId = '0'.repeat(30) + '1a';
	await sighting(directory, id('1'), '2026-12-06T08:00:00');
	await sighting(directory, id('2'), '2026-12-06T09:00:00');
	await sighting(directory, id('3'), '2026-12-06T10:00:00');
	await sighting(directory, overflowId, '2026-12-06T11:00:00');
	await writeJson(path.join(directory, 'provided.json'), {
		version: 1,
		names: {
			[id('1')]: { name: '45', by: 'agrigate' },
			[id('2')]: { name: '67', by: 'agrigate' },
			[id('3')]: { name: '89', by: 'agrigate' },
			[overflowId]: { name: '89', by: 'agrigate' }
		}
	});
	const suspects = [
		{ id: id('1'), given: '45', suggested: '89', quarantined: true },
		{ id: id('2'), given: '67', suggested: '89', quarantined: false }
	];
	await writeJson(path.join(directory, 'seen.json'), {
		version: 1,
		threshold: 0.35,
		cameras: {},
		last: {},
		suspects,
		quarantined: [id('1'), overflowId]
	});

	assert.deepEqual((await folder.named()).map((item) => item.id).sort(), [id('3')]);

	// Reference selection for review cards skips quarantined sightings beyond the capped list.
	const pending = await folder.pendingSuspects(suspects, [id('1'), overflowId]);
	assert.equal(pending[0].reference?.id, id('3'));

	// Once a person confirms or changes a flagged sighting, it is exported with its confirmed flag.
	await folder.name([id('1')], '89', false);
	await folder.name([id('2')], '67', true);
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

test('buildProviderPlaces derives marked, found, looking (including 0), and off states from config', () => {
	const streams = [
		{ id: 'cam-1', source: 'rtsp://camera.local/cam-1' },
		{ id: 'cam-2', source: 'rtsp://camera.local/cam-2' }
	];
	const known = [
		{ name: 'Robot 1', kind: 'milkingRobot', driver: 'astronaut', connected: true, last: null },
		{ name: 'Robot 2', kind: 'milkingRobot', driver: 'astronaut', connected: true, last: null },
		{ name: 'Robot 3', kind: 'milkingRobot', driver: 'astronaut', connected: true, last: null }
	];
	const places = buildProviderPlaces({
		known,
		streams,
		exits: {
			'rtsp://camera.local/cam-1': {
				'Robot 1': [0.4, 0.5],
				'Robot 2': 'auto'
			},
			'rtsp://camera.local/cam-2': {
				'Robot 2': 'auto',
				'Robot 3': 'auto'
			}
		},
		foundExits: {
			'rtsp://camera.local/cam-1': { 'Robot 2': [0.6, 0.3], 'Robot 3': [0.2, 0.2] },
			'rtsp://camera.local/cam-2': { 'Robot 1': [0.5, 0.5] }
		},
		findingProgress: {
			'rtsp://camera.local/cam-1': { 'Robot 3': 7 },
			'rtsp://camera.local/cam-2': { 'Robot 2': 4 }
		},
		tallies: {
			'rtsp://camera.local/cam-1': {
				'Robot 1': { left: 12, named: 11 },
				'Robot 2': { left: 10, named: 9 },
				'Robot 3': { left: 10, named: 1 }
			},
			'rtsp://camera.local/cam-2': {
				'Robot 1': { left: 10, named: 2 },
				'Robot 2': { left: 5, named: 0 }
			}
		}
	});
	const byName = Object.fromEntries(places.map((item) => [item.name, item]));

	// Robot 1: marked on cam-1 (with tally), off on cam-2 despite stale exits/tallies.
	assert.equal(placeCameraMode(byName['Robot 1'], 'cam-1'), 'marked');
	assert.equal(placeCameraMode(byName['Robot 1'], 'cam-2'), 'off');
	assert.deepEqual(byName['Robot 1'].exits, { 'cam-1': [0.4, 0.5] });
	assert.deepEqual(byName['Robot 1'].found, {});
	assert.deepEqual(byName['Robot 1'].named, { 'cam-1': { left: 12, named: 11 } });

	// Robot 2: auto-found on cam-1 (with tally), auto-looking (4 let-outs, no tally) on cam-2.
	assert.equal(placeCameraMode(byName['Robot 2'], 'cam-1'), 'found');
	assert.equal(placeCameraMode(byName['Robot 2'], 'cam-2'), 'looking');
	assert.deepEqual(byName['Robot 2'].found, { 'cam-1': [0.6, 0.3] });
	assert.deepEqual(byName['Robot 2'].finding, { 'cam-2': 4 });
	assert.deepEqual(byName['Robot 2'].named, { 'cam-1': { left: 10, named: 9 } });

	// Robot 3: off on cam-1 despite stale exits/finding/tallies, auto-looking with 0 let-outs on cam-2.
	assert.equal(placeCameraMode(byName['Robot 3'], 'cam-1'), 'off');
	assert.equal(placeCameraMode(byName['Robot 3'], 'cam-2'), 'looking');
	assert.deepEqual(byName['Robot 3'].found, {});
	assert.deepEqual(byName['Robot 3'].finding, { 'cam-2': 0 });
	assert.deepEqual(byName['Robot 3'].named, {});
});

test('overview reports hasColour and namingNotice handles day, night and IR-only thresholds', async (t) => {
	const { namingNotice } = await import('../src/lib/individuals.ts');
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	const monoId = id('a');
	await writeJson(path.join(directory, 'sightings', monoId, 'sighting.json'), {
		version: 1,
		id: monoId,
		camera: 'a'.repeat(12),
		label: 'cow',
		track: 1,
		seen: '2026-10-01T22:00:00',
		crops: 1,
		outlines: [],
		monochrome: true
	});
	await folder.name([monoId], '412');
	assert.equal((await folder.overview()).hasColour, false);

	const colourId = id('b');
	await writeJson(path.join(directory, 'sightings', colourId, 'sighting.json'), {
		version: 1,
		id: colourId,
		camera: 'a'.repeat(12),
		label: 'cow',
		track: 2,
		seen: '2026-10-02T10:00:00',
		crops: 1,
		outlines: [],
		monochrome: false
	});
	await folder.name([colourId], '233');
	assert.equal((await folder.overview()).hasColour, true);

	const irOnly = { namedCount: 4, namedDays: 2, hasColour: false };
	const mixed = { namedCount: 4, namedDays: 2, hasColour: true };
	assert.equal(namingNotice(false, mixed, { threshold: null, gray: null }), null);
	assert.equal(
		namingNotice(
			true,
			{ namedCount: 1, namedDays: 1, hasColour: true },
			{ threshold: null, gray: null }
		),
		'second'
	);
	assert.equal(
		namingNotice(
			true,
			{ namedCount: 3, namedDays: 1, hasColour: true },
			{ threshold: null, gray: null }
		),
		'more-days'
	);
	assert.equal(namingNotice(true, mixed, { threshold: null, gray: null }), 'waiting');
	assert.equal(
		namingNotice(true, mixed, { threshold: 0.3, gray: { threshold: null } }),
		'night-waiting'
	);
	assert.equal(
		namingNotice(true, mixed, { threshold: null, gray: { threshold: 0.28 } }),
		'day-waiting'
	);
	assert.equal(namingNotice(true, irOnly, { threshold: null, gray: { threshold: 0.28 } }), null);
	assert.equal(namingNotice(true, mixed, { threshold: 0.3, gray: { threshold: 0.28 } }), null);
});

test('the herd is listed by number with the number on each ear tag, or it is said why not', async (t) => {
	let answer: () => Response = () =>
		Response.json({
			animals: [
				{ number: '45', lifeNumber: 'NL 673122467 5', workNumber: '' },
				{ number: '7', lifeNumber: 'DE 0123456789', workNumber: '88' },
				{ number: '112', lifeNumber: 'NL 100005359 4' },
				{ number: '', lifeNumber: 'NL 999990001 2' },
				{ number: '12', lifeNumber: null }
			]
		});
	const requests: string[] = [];
	t.mock.method(globalThis, 'fetch', async (url: string) => {
		requests.push(url);
		return answer();
	});
	assert.deepEqual(await agrigateHerd({ url: 'http://farm.local:8099/' }), [
		{ number: '7', tag: '88' },
		{ number: '12', tag: '' },
		{ number: '45', tag: '2467' },
		{ number: '112', tag: '5359' }
	]);
	assert.deepEqual(requests, ['http://farm.local:8099/api/cow/animals']);
	answer = () => Response.json({}, { status: 401 });
	assert.equal(await agrigateHerd({}), 'token');
	answer = () => {
		throw new TypeError('fetch failed');
	};
	assert.equal(await agrigateHerd({}), 'unreachable');
});

test('who a reader named is counted per name with the newest sighting, unless a person changed it', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await sighting(directory, id('2'), '2026-10-02T12:00:00');
	await sighting(directory, id('3'), '2026-10-03T12:00:00');
	await sighting(directory, id('4'), '2026-10-04T12:00:00');
	const given = (name: string, by: string) => ({ name, by });
	await writeFile(
		path.join(directory, 'provided.json'),
		JSON.stringify({
			version: 1,
			names: {
				[id('1')]: given('45', 'ear-tag'),
				[id('2')]: given('45', 'ear-tag'),
				[id('3')]: given('12', 'ear-tag'),
				[id('4')]: given('45', 'agrigate')
			}
		})
	);
	const read = async () =>
		Object.fromEntries(
			[...(await folder.readNames(['ear-tag']))].map(([name, { count, latest }]) => [
				name,
				[count, latest.id]
			])
		);
	assert.deepEqual(await read(), { '45': [2, id('2')], '12': [1, id('3')] });
	await folder.name([id('2')], '46');
	await folder.unname([id('3')]);
	assert.deepEqual(await read(), { '45': [1, id('1')] });
});

test('ear tags are read on the cameras chosen, and read as the herd’s numbers while Agrigate is connected', async (t) => {
	const { files, store } = await settingsStore(t);
	const sources = ['rtsp://camera.local/barn', 'rtsp://camera.local/exit'];
	const detector = {
		detection: { source: sources },
		yolo: { model: 'cows-seg.onnx', task: 'segment', tracking: true }
	};
	const reader = {
		finder: 'finder.onnx',
		lines: 'lines.onnx',
		reader: 'reader.onnx',
		...readerRules
	};
	await writeJson(files.config, {
		detectors: [detector],
		individuals: cowIndividuals({ providers: { readers: { 'ear-tag': reader } } })
	});
	await writeJson(files.app, {});
	const tags = async () => (await store.read()).config.individuals?.providers?.readers?.['ear-tag'];
	const [barn, exit] = (await store.read()).app.streams;

	await store.saveReaderCameras([barn.id]);
	assert.deepEqual((await tags())?.cameras, [sources[0]]);
	await store.saveReaderCameras([]);
	assert.deepEqual((await tags())?.cameras, []);
	// On every camera is the default, which a camera added later follows too.
	await store.saveReaderCameras([exit.id, barn.id]);
	assert.equal('cameras' in (await tags())!, false);
	await assert.rejects(store.saveReaderCameras(['removed']), /no longer exists/);

	await store.saveIdentityProvider({ url: 'http://192.168.1.20:8099', token: '' });
	assert.equal((await tags())?.herd, true);
	await store.saveReaderCameras([barn.id]);
	const moved = 'rtsp://camera.local/moved';
	await store.saveCamera({ id: barn.id, source: moved, label: 'Barn' });
	assert.deepEqual((await tags())?.cameras, [moved]);
	await store.saveIdentityProvider(null);
	assert.deepEqual(await tags(), { ...reader, cameras: [moved] });
});

test('what an installation chose of its readers is its own, kept when the preset gets newer settings', async (t) => {
	const { files, store } = await settingsStore(t);
	const sources = ['rtsp://camera.local/barn', 'rtsp://camera.local/exit'];
	await writeJson(files.config, { detectors: [] });
	await writeJson(files.app, {});
	for (const source of sources) await store.saveCamera({ source, label: source.slice(-4) });
	const reader = {
		finder: 'finder.onnx',
		lines: 'lines.onnx',
		reader: 'reader.onnx',
		...readerRules
	};
	const preset = (confidence: number) =>
		identityFromFile('cow.json', {
			individuals: cowIndividuals({
				providers: { readers: { 'ear-tag': { ...reader, confidence } } }
			}),
			detector: { yolo: { model: 'cows-seg.onnx', task: 'segment', tracking: true } }
		});
	const cow = preset(0.9);
	await store.saveIdentity(cow, { source: sources });
	await store.saveIdentityProvider({ url: 'http://192.168.1.20:8099', token: '' });
	const [barn] = (await store.read()).app.streams;
	await store.saveReaderCameras([barn.id]);
	// Choosing cameras and connecting Agrigate is not a change to what the preset set.
	assert.equal(newerIdentity(await store.read(), [cow]), undefined);

	const newer = preset(0.95);
	assert.equal(await store.followIdentity(newer), true);
	assert.deepEqual((await store.read()).config.individuals?.providers?.readers, {
		'ear-tag': { ...reader, confidence: 0.95, herd: true, cameras: [sources[0]] }
	});
});
