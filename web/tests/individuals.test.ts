import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';
import { unzipSync } from 'fflate';
import * as v from 'valibot';
import { exitPoint, identityInput } from '../src/lib/individuals.ts';
import { agrigatePlaces } from '../src/lib/server/agrigate.ts';
import {
	identityVersion,
	newerIdentity,
	type Watched
} from '../src/lib/server/configuration/followed-presets.ts';
import { identityFromFile } from '../src/lib/server/configuration/preset-files.ts';
import { exportIdentities } from '../src/lib/server/identities-export.ts';
import { IndividualsFolder, SightingMissingError } from '../src/lib/server/individuals-folder.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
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

async function groups(directory: string, ...groups: [string[], string[]][]) {
	await writeFile(
		path.join(directory, 'groups.json'),
		JSON.stringify({
			version: 1,
			model: 'f'.repeat(16),
			groups: groups.map(([sightings, names]) => ({
				sightings,
				suggestions: names.map((name, index) => ({ name, score: 0.9 - index / 10 }))
			}))
		})
	);
}

test('unnamed sightings are listed in the look-alike groups the detector made, then ungrouped ones newest first', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.overview(), {
		groups: [],
		moreGroups: 0,
		unnamed: 0,
		named: [],
		namedDays: 0
	});

	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await sighting(directory, id('2'), '2026-10-01T12:05:00');
	await sighting(directory, id('3'), '2026-10-02T08:00:00');
	await sighting(directory, id('4'), '2026-10-02T09:00:00');
	await sighting(directory, id('5'), '2026-10-03T09:00:00');
	await groups(directory, [[id('1'), id('2')], ['412']], [[id('3')], []]);
	await folder.name([id('3')], '233');

	const overview = await folder.overview();
	assert.deepEqual(
		overview.groups.map((group) => [group.ids, group.suggestions, group.shown.map((s) => s.id)]),
		[
			[[id('1'), id('2')], ['412'], [id('1'), id('2')]],
			[[id('5')], [], [id('5')]],
			[[id('4')], [], [id('4')]]
		]
	);
	assert.equal(overview.unnamed, 4);
	assert.deepEqual(overview.named, [
		{
			name: '233',
			ids: [id('3')],
			shown: [
				{ id: id('3'), seen: '2026-10-02T08:00:00', crops: 1, outlines: [outline], reads: [] }
			],
			days: 1
		}
	]);
});

test('groups that look like an individual named on few days come first, with its latest named picture to compare', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const [digit, day] of [
		['1', '01'],
		['2', '02'],
		['3', '03'],
		['4', '01'],
		['5', '02'],
		['6', '04'],
		['7', '04'],
		['8', '04']
	])
		await sighting(directory, id(digit), `2026-10-${day}T12:00:00`);
	await folder.name([id('1'), id('2'), id('3')], '412');
	await folder.name([id('4'), id('5')], '87');
	await groups(directory, [[id('6')], ['412', '87']], [[id('7')], ['87']], [[id('8')], []]);

	const overview = await folder.overview();
	assert.deepEqual(
		overview.named.map((identity) => [identity.name, identity.days]),
		[
			['87', 2],
			['412', 3]
		]
	);
	assert.deepEqual(
		overview.groups.map((group) => [group.ids, group.suggestions[0], group.reference?.id]),
		[
			[[id('7')], '87', id('5')],
			[[id('6')], '412', id('3')],
			[[id('8')], undefined, undefined]
		]
	);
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

test('a sighting thrown away is listed no more, and is left for the detector to remove while it has no name', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	for (const digit of ['1', '2', '3', '4'])
		await sighting(directory, id(digit), `2026-10-0${digit}T12:00:00`);
	await writeFile(
		path.join(directory, 'provided.json'),
		JSON.stringify({ version: 1, names: { [id('4')]: { name: '87', by: 'agrigate' } } })
	);
	await groups(directory, [[id('1'), id('2')], []]);
	const discarded = async () =>
		JSON.parse(await readFile(path.join(directory, 'names.json'), 'utf8')).discarded;

	// Only one without a name is thrown away: not a provider's either.
	await folder.name([id('3')], '412');
	await folder.discard([id('1'), id('3'), id('4')]);
	assert.deepEqual(await discarded(), [id('1')]);
	const overview = await folder.overview();
	assert.deepEqual(
		overview.groups.map((group) => group.ids),
		[[id('2')]]
	);
	assert.equal(overview.unnamed, 1);
	assert.deepEqual(
		overview.named.map((identity) => identity.name),
		['87', '412']
	);

	// Named after all, it stays; one the detector removed is listed no longer.
	await folder.name([id('1')], '233');
	assert.deepEqual(await discarded(), []);
	await folder.discard([id('2')]);
	assert.deepEqual(await discarded(), [id('2')]);
	await rm(path.join(directory, 'sightings', id('2')), { recursive: true });
	await folder.unname([id('3')]);
	assert.deepEqual(await discarded(), []);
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
	const [group] = (await folder.overview()).groups;
	assert.deepEqual(group.shown[0].reads, [read]);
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

	// A place that an earlier version marked by where it stands as well loses that area.
	const area = [
		[0.1, 0.2],
		[0.4, 0.2],
		[0.4, 0.9]
	];
	const marked = (await store.read()).config;
	Object.assign(marked.individuals!.providers!.agrigate!, {
		places: { [moved]: { 'Robot 1': area, Gate: area } }
	});
	await writeJson(files.config, marked);
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit });
	assert.deepEqual((await agrigate())?.places, { [moved]: { Gate: area } });
	await store.savePlace({ camera: camera.id, place: 'Gate', exit: null });
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit: null });
	assert.deepEqual(await agrigate(), { url: connection.url, token: 'farm-secret' });

	// Clearing where nothing is marked changes no setting and still starts the detector again: it
	// reads what it found by itself only as it starts.
	calls.length = 0;
	await store.savePlace({ camera: camera.id, place: 'Robot 1', exit: null });
	assert.deepEqual(calls, ['apply']);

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

test('where an individual comes out is the point as marked, or the middle of an area an earlier version marked', () => {
	assert.deepEqual(exitPoint([0.45, 0.4]), [0.45, 0.4]);
	const box: [number, number][] = [
		[0.25, 0.25],
		[0.75, 0.25],
		[0.75, 0.75],
		[0.25, 0.75]
	];
	assert.deepEqual(exitPoint(box), [0.5, 0.5]);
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

test('an installation’s own model comes in place of the preset’s and stays when the preset changes', async (t) => {
	const { files, store } = await settingsStore(t);
	await writeJson(files.config, { detectors: [] });
	await writeJson(files.app, {});
	const own = 'https://models.example.test/own.onnx';
	const cow = identityFromFile('cow.json', { individuals: cowIndividuals() });
	await store.saveIdentity(cow, undefined, true, own);
	let saved = await store.read();
	assert.equal(saved.config.individuals?.model, own);
	assert.deepEqual(saved.app.identity, {
		preset: 'cow',
		presetVersion: identityVersion(cow.individuals),
		ownModel: true
	});
	assert.equal(newerIdentity(saved, [cow]), undefined);

	// A newer file is followed and the own model stays, also when the preset names one.
	const newer = identityFromFile('cow.json', {
		individuals: cowIndividuals({ model: 'https://models.example.test/herd.onnx', precision: 0.95 })
	});
	assert.equal(await store.followIdentity(newer), true);
	saved = await store.read();
	assert.equal(saved.config.individuals?.model, own);
	assert.equal(saved.config.individuals?.precision, 0.95);
	assert.equal(await store.followIdentity(newer), false);

	// Saved again without a word about the model, it stays; an empty link takes it away.
	await store.saveIdentity(newer);
	assert.equal((await store.read()).config.individuals?.model, own);
	await store.saveIdentity(newer, undefined, true, '');
	saved = await store.read();
	assert.equal(saved.config.individuals?.model, newer.individuals.model);
	assert.equal('ownModel' in saved.app.identity!, false);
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
	const own = 'https://example.com/herd.onnx';
	await store.saveIdentity(cow, { source: [source] }, true, own);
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

test('the named sightings are exported with a code for each individual, not its name', async (t) => {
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

	async function exported() {
		const response = await exportIdentities(folder, request);
		const files = unzipSync(new Uint8Array(await response.arrayBuffer()));
		const manifest = JSON.parse(new TextDecoder().decode(files['manifest.json']));
		return { response, files, manifest };
	}
	const { response, files, manifest } = await exported();
	const farm: string = manifest.farm_id;
	assert.match(farm, /^[a-f0-9]{8}$/);
	assert.match(
		response.headers.get('content-disposition')!,
		new RegExp(`filename="AI-Detector-identities-${farm}-\\d{4}-\\d\\d-\\d\\d\\.zip"`)
	);
	// Only pictures of named sightings, and nothing that says who they are called.
	assert.deepEqual(Object.keys(files).sort(), [
		`foto/${id('1')}/crop-1.jpg`,
		`foto/${id('2')}/crop-1.jpg`,
		`foto/${id('3')}/crop-1.jpg`,
		'manifest.json'
	]);
	assert.doesNotMatch(JSON.stringify(manifest), /"412"|"87"/);
	const [first, second, third] = manifest.photos;
	assert.deepEqual(first, {
		key: `${farm}:${id('1')}-1`,
		cow: first.cow,
		label: 'cow',
		t: new Date('2026-10-01T12:00:00').getTime() / 1000,
		camera: 'c'.repeat(12),
		track: 1,
		source: 'agrigate',
		confirmed: false,
		monochrome: null,
		visit: id('1'),
		file: `foto/${id('1')}/crop-1.jpg`,
		// The SHA-256 of the picture, by which a receiver leaves out one it already has.
		sha256: createHash('sha256').update('picture').digest('hex'),
		outline
	});
	assert.match(first.cow, new RegExp(`^${farm}-[a-f0-9]{16}$`));
	assert.equal(second.cow, first.cow);
	assert.notEqual(third.cow, first.cow);
	assert.deepEqual([second.source, third.source], ['person', 'ear-tag']);
	assert.deepEqual(manifest.cows, [first.cow, third.cow].sort());

	// The same individual keeps its code in the next export.
	assert.deepEqual((await exported()).manifest.cows, manifest.cows);
});

test('seen snapshot and exit-finder progress default empty and read detector files', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const folder = new IndividualsFolder(directory);
	assert.deepEqual(await folder.seen(), {
		threshold: null,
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
		cameras: snapshot.cameras,
		last: snapshot.last,
		suspects: [],
		quarantined: []
	});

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

test('identityInput accepts empty, http(s) URLs, and local .onnx paths', () => {
	for (const valid of [
		'',
		'https://example.com/models/cow.onnx',
		'http://localhost:8000/cow.onnx',
		'/opt/models/cow.onnx',
		'/Users/farm/My Models/cow.onnx',
		'models/cow.onnx',
		'C:\\models\\cow.onnx'
	]) {
		const parsed = v.safeParse(identityInput, { id: 'cow', model: valid });
		assert.equal(parsed.success, true, `expected valid: ${valid}`);
	}
	for (const invalid of [
		'https://example.com/models/cow.pt',
		'ftp://example.com/models/cow.onnx',
		'https://bad url/cow.onnx',
		'.onnx',
		'/tmp/.onnx'
	]) {
		const parsed = v.safeParse(identityInput, { id: 'cow', model: invalid });
		assert.equal(parsed.success, false, `expected invalid: ${invalid}`);
	}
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
