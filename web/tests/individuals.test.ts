import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import { unzipSync } from 'fflate';
import type { Finding } from '../src/lib/generated/contract.ts';
import { providerPlaces, suggestsOnly, type PicturePoint } from '../src/lib/individuals.ts';
import { cameraId } from '../src/lib/server/configuration/cameras.ts';
import { exportIdentities } from '../src/lib/server/identities-export.ts';
import { IndividualsFolders } from '../src/lib/server/individuals-folder.ts';
import { readJson, writeJson } from '../src/lib/server/json-file.ts';
import { temporaryDirectory } from './support/files.ts';
import { UserError } from '../src/lib/user-error.ts';

/** What is kept of cows, in an individuals folder of its own. */
async function individualsFolder(t: TestContext) {
	const individuals = new IndividualsFolders(await temporaryDirectory(t, 'individuals-'));
	const folder = individuals.of('cow');
	await mkdir(folder.directory);
	return { individuals, folder, directory: folder.directory };
}

const id = (digit: string) => digit.repeat(32);

/** The outline of its one picture, as a segmentation model gave it. */
const outline: [number, number][] = [
	[1, 2],
	[30, 2],
	[30, 40]
];
const points = '1,2 30,2 30,40';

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

/** The names that the detector kept, each with who gave it. */
const provided = (directory: string, names: Record<string, { name: string; by: string }>) =>
	writeJson(path.join(directory, 'provided.json'), { version: 1, names });

test('the floors that cameras share come with their pictures', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	assert.deepEqual(await folder.maps(), []);

	const view = { focal: 1, bend: 0, tilt: 1, roll: 0, height: 3, x: 1, y: 2, turn: 0 };
	const name = cameraId('rtsp://barn/stream');
	const map = {
		cameras: { [name]: view },
		width: 12,
		height: 8,
		size: 1.6,
		level: 0.8,
		places: 40
	};
	await writeFile(path.join(directory, `map-${name}.webp`), 'picture');
	await writeJson(path.join(directory, 'maps.json'), { version: 1, maps: { [name]: map } });

	const [{ picture, drawn, ...kept }] = await folder.maps();
	assert.deepEqual(kept, { ...map, kind: 'cow' });
	assert.ok(Date.now() - drawn < 60_000);
	assert.equal(folder.mapPicture(picture), path.join(directory, `map-${name}.webp`));
	assert.equal(folder.mapPicture('../maps.json'), null);

	await rm(folder.mapPicture(picture)!);
	assert.deepEqual(await folder.maps(), []);
});

test('overview starts empty and lists named individuals newest sighting first', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	assert.deepEqual(await folder.overview(), { named: [], hasColour: false });

	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await sighting(directory, id('2'), '2026-10-01T12:05:00');
	await sighting(directory, id('3'), '2026-10-02T08:00:00');
	await folder.name([id('3')], '233');

	assert.deepEqual((await folder.overview()).named, [
		{
			name: '233',
			ids: [id('3')],
			shown: [
				{ kind: 'cow', id: id('3'), seen: '2026-10-02T08:00:00', crops: 1, outlines: [points] }
			],
			days: 1,
			provided: false
		}
	]);
});

test('naming reuses existing spelling ignoring case, keeping exact match when duplicates pre-exist', async (t) => {
	const { directory, folder } = await individualsFolder(t);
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
	const { directory, folder } = await individualsFolder(t);
	for (const digit of ['1', '2', '3', '4'])
		await sighting(directory, id(digit), `2026-10-0${digit}T12:00:00`);
	await provided(directory, {
		[id('3')]: { name: '412', by: 'agrigate' },
		[id('4')]: { name: 'bella', by: 'person' }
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
	const { directory, folder } = await individualsFolder(t);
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
	const { directory, folder } = await individualsFolder(t);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	assert.ok(await folder.sighting(id('1')));

	await rm(path.join(directory, 'sightings', id('1')), { recursive: true });
	await assert.rejects(folder.name([id('1')], 'Bella'), UserError);
	await assert.rejects(readFile(path.join(directory, 'names.json')), { code: 'ENOENT' });
	assert.deepEqual(await folder.nameList(), []);
});

/** Someone an outside system knows, with the number she carries for life. */
const cow = (name: string, life: string) => ({
	name,
	numbers: [],
	long_numbers: [life],
	facts: {}
});

test('an individual that gets another number keeps her pictures, apart from those of who had it', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	const [hers, own, former, moved, late] = ['1', '2', '3', '4', '5'].map(id);
	await sighting(directory, hers, '2026-10-01T12:00:00');
	await sighting(directory, own, '2026-10-02T12:00:00');
	await sighting(directory, former, '2026-10-02T13:00:00');
	await sighting(directory, moved, '2026-10-02T14:00:00');
	await provided(directory, {
		[hers]: { name: '3055', by: 'ear-tag' },
		[former]: { name: '6', by: 'agrigate' },
		[moved]: { name: '9', by: 'agrigate' }
	});
	await folder.name([own], '3055');
	const names = async () =>
		Object.fromEntries((await folder.overview()).named.map(({ name, ids }) => [name, ids]));
	const files = () =>
		Promise.all(
			['names.json', 'provided.json'].map((file) => readFile(path.join(directory, file), 'utf8'))
		);
	const given = await files();

	const herd = [cow('3055', 'NL88493055'), cow('6', 'NL64002489'), cow('9', 'NL93662349')];
	await folder.renumber(herd);
	assert.deepEqual(await names(), { 6: [former], 9: [moved], 3055: [own, hers] });

	// Cow 6 left, and the heifer got her collar; 9 and 12 changed too.
	await folder.renumber([cow('6', 'NL88493055'), cow('12', 'NL93662349')]);
	const today = JSON.parse(
		await readFile(path.join(directory, 'numbers.json'), 'utf8')
	).checked.slice(0, 10);
	const after = { 6: [own, hers], 12: [moved], [`6 (${today})`]: [former] };
	assert.deepEqual(await names(), after);
	// Nothing that was given is written over, and looking again changes nothing.
	assert.deepEqual(await files(), given);
	await folder.renumber([cow('6', 'NL88493055'), cow('12', 'NL93662349')]);
	// Nor does a system that does not know anyone yet.
	await folder.renumber([]);
	assert.deepEqual(await names(), after);

	// What was still kept under the number of before follows, and she can change once more.
	await sighting(directory, late, '2026-10-03T12:00:00');
	await provided(directory, {
		...JSON.parse(given[1]).names,
		[late]: { name: '3055', by: 'ear-tag' }
	});
	await folder.renumber([cow('21', 'NL88493055'), cow('12', 'NL93662349')]);
	assert.deepEqual(await names(), {
		12: [moved],
		21: [late, own, hers],
		[`6 (${today})`]: [former]
	});
	// Back to the first is as it was given.
	await folder.renumber([cow('3055', 'NL88493055'), cow('12', 'NL93662349')]);
	assert.deepEqual((await names())['3055'], [late, own, hers]);
});

test('two that swap numbers swap their pictures, and a name that is given since stays', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await sighting(directory, id('2'), '2026-10-01T13:00:00');
	await provided(directory, {
		[id('1')]: { name: '6', by: 'agrigate' },
		[id('2')]: { name: '9', by: 'agrigate' }
	});
	await folder.renumber([cow('6', 'NL1'), cow('9', 'NL2')]);
	await folder.renumber([cow('9', 'NL1'), cow('6', 'NL2')]);
	const lookup = async () => (await folder.nameLookup())(id('1'));
	assert.equal(await lookup(), '9');
	await folder.name([id('1')], '6');
	assert.equal(await lookup(), '6');
	assert.equal(await (await folder.nameLookup())(id('2')), '6');
});

test('who had another number before this was kept is known by the tag she wears', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	for (const each of ['1', '2', '3', '4'])
		await sighting(directory, id(each), '2026-10-01T12:00:00');
	await provided(directory, {
		[id('1')]: { name: '3055', by: 'ear-tag' },
		// Carried by two, by nobody, and too short to tell.
		[id('2')]: { name: '4000', by: 'ear-tag' },
		[id('3')]: { name: '2467', by: 'agrigate' },
		[id('4')]: { name: '55', by: 'agrigate' }
	});
	await folder.renumber([cow('6', 'NL88493055'), cow('7', 'NL114000'), cow('8', 'NL224000')]);
	assert.deepEqual(await folder.nameList(), ['6', '55', '2467', '4000']);
});

test('naming writes the whole names file the detector reads, and a name can be taken off again', async (t) => {
	const { directory, folder } = await individualsFolder(t);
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
		kind: 'cow',
		id: id('3'),
		seen: '2026-10-02T13:00:00',
		crops: 1,
		outlines: [points],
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
	const { directory, folder } = await individualsFolder(t);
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
	const { directory, folder } = await individualsFolder(t);
	for (const digit of ['1', '2', '3']) await sighting(directory, id(digit), '2026-10-01T12:00:00');
	await provided(directory, {
		[id('1')]: { name: '412', by: 'agrigate' },
		[id('2')]: { name: '412', by: 'agrigate' },
		[id('3')]: { name: '87', by: 'agrigate' }
	});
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
	const { directory, folder } = await individualsFolder(t);
	for (const digit of ['1', '2', '3', '4'])
		await sighting(directory, id(digit), `2026-10-0${digit}T12:00:00`);
	await provided(directory, {
		[id('2')]: { name: '412', by: 'agrigate' },
		[id('4')]: { name: '87', by: 'agrigate' }
	});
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
	const { directory, folder } = await individualsFolder(t);
	await sighting(directory, id('1'), '2026-10-01T12:00:00');
	await assert.rejects(folder.name([id('1'), id('9')], '412'), UserError);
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
	const { directory, folder } = await individualsFolder(t);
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

test('how the naming at a place goes is read as the detector wrote it, and nothing before it did', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	assert.deepEqual(await folder.tallies(), {});
	const places = { barn: { 'Robot 1': { left: 8, named: 6 } } };
	await writeJson(path.join(directory, 'places.json'), { version: 1, places });
	assert.deepEqual(await folder.tallies(), places);
});

test('where the detector found a place’s exit is read, and taken out to have it found again', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	assert.deepEqual(await folder.exits(), {});
	await folder.forgetExit('barn', 'Robot 1');
	const counting = found(null, 4);
	const exits = { barn: { 'Robot 1': found([0.45, 0.4]), 'Robot 2': counting } };
	const file = path.join(directory, 'exits.json');
	await writeJson(file, { version: 1, exits });
	assert.deepEqual(await folder.exits(), exits);
	await folder.forgetExit('barn', 'Robot 1');
	await folder.forgetExit('yard', 'Robot 1');
	assert.deepEqual(await readJson(file), {
		version: 1,
		exits: { barn: { 'Robot 2': counting } }
	});
});

test('the named sightings are exported with their names and manifest', async (t) => {
	const { individuals, directory, folder } = await individualsFolder(t);
	const request = new Request('http://localhost/identities/export');
	assert.equal((await exportIdentities(individuals, request)).status, 404);

	for (const digit of ['1', '2', '4']) await sighting(directory, id(digit), '2026-10-01T12:00:00');
	await sighting(directory, id('3'), '2026-10-01T12:00:00');
	// One a provider named at a place, one of a track a person named, and one whose tag was read.
	await provided(directory, {
		[id('1')]: { name: '412', by: 'agrigate' },
		[id('2')]: { name: '412', by: 'person' },
		[id('3')]: { name: '87', by: 'ear-tag' }
	});
	assert.deepEqual(
		(await Array.fromAsync(folder.named())).map((one) => [
			one.id,
			one.name,
			one.source,
			one.camera
		]),
		[
			[id('1'), '412', 'agrigate', 'c'.repeat(12)],
			[id('2'), '412', 'person', 'c'.repeat(12)],
			[id('3'), '87', 'ear-tag', 'c'.repeat(12)]
		]
	);

	const response = await exportIdentities(individuals, request);
	const files = unzipSync(new Uint8Array(await response.arrayBuffer()));
	const manifest = JSON.parse(new TextDecoder().decode(files['manifest.json']));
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
		kind: 'cow',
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
});

test('who is seen is read as the detector wrote it, and nothing before it did', async (t) => {
	const { directory, folder } = await individualsFolder(t);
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

test('a doubted name is asked about and left out of an export until a person looked at it', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	for (const digit of ['1', '2', '3']) await sighting(directory, id(digit), '2026-12-06T08:00:00');
	await provided(directory, {
		[id('1')]: { name: '45', by: 'agrigate' },
		[id('2')]: { name: '67', by: 'agrigate' },
		[id('3')]: { name: '89', by: 'agrigate' }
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
		(await Array.fromAsync(folder.named())).map((item) => item.id),
		[id('3')]
	);

	// It is settled at once, before the detector writes its file again.
	await folder.name([id('1')], '89');
	await folder.name([id('2')], '67', true);
	assert.deepEqual(await asked(), []);
	assert.deepEqual(
		(await Array.fromAsync(folder.named()))
			.map((item) => [item.id, item.name, item.source, item.confirmed])
			.sort(),
		[
			[id('1'), '89', 'person', false],
			[id('2'), '67', 'person', true],
			[id('3'), '89', 'agrigate', false]
		]
	);
});

test('sightingCounts counts existing named and unnamed sighting folders while ignoring stale IDs and pending', async (t) => {
	const { directory, folder } = await individualsFolder(t);
	assert.deepEqual(await folder.sightingCounts(), { named: 0, other: 0 });
	await sighting(directory, id('1'), '2026-12-06T08:00:00');
	await sighting(directory, id('2'), '2026-12-06T09:00:00');
	await sighting(directory, id('3'), '2026-12-06T10:00:00');
	await mkdir(path.join(directory, 'sightings', '.pending'), { recursive: true });
	await folder.name([id('1')], 'Bella');
	await provided(directory, {
		[id('2')]: { name: 'Clara', by: 'agrigate' },
		[id('9')]: { name: 'Ghost', by: 'agrigate' }
	});
	assert.deepEqual(await folder.sightingCounts(), { named: 2, other: 1 });
});

test('nameLookup distinguishes assigned names, present unnamed sightings, discarded sightings, and missing folders', async (t) => {
	const { directory, folder } = await individualsFolder(t);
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

test('each kind has its own names, and a recording goes by those of its kind', async (t) => {
	const { individuals, directory, folder: cows } = await individualsFolder(t);
	const goats = individuals.of('goat');
	assert.deepEqual(
		(await individuals.all()).map(({ kind }) => kind),
		['cow']
	);
	await sighting(directory, id('1'), '2026-12-06T08:00:00');
	await sighting(goats.directory, id('2'), '2026-12-06T09:00:00');
	await cows.name([id('1')], '412');
	await goats.name([id('2')], '412');
	await goats.name([id('2')], '87');
	assert.deepEqual([await cows.nameList(), await goats.nameList()], [['412'], ['87']]);

	const nameOf = await individuals.nameLookup();
	assert.equal(nameOf({ kind: 'cow', sighting: id('1') }), '412');
	assert.equal(nameOf({ kind: 'goat', sighting: id('2') }), '87');
	for (const kind of ['goat', 'sheep']) assert.equal(nameOf({ kind, sighting: id('1') }), null);

	const request = new Request('http://localhost/identities/export');
	const response = await exportIdentities(individuals, request);
	const files = unzipSync(new Uint8Array(await response.arrayBuffer()));
	const { photos } = JSON.parse(new TextDecoder().decode(files['manifest.json']));
	assert.deepEqual(
		photos.map(({ kind, individual }: Record<string, string>) => `${kind} ${individual}`).sort(),
		['cow 412', 'goat 87']
	);
});

test('what test versions kept before there were kinds becomes that of cows, once', async (t) => {
	const directory = await temporaryDirectory(t, 'individuals-');
	const individuals = new IndividualsFolders(directory);
	await individuals.adopt('cow');
	assert.deepEqual(await individuals.all(), []);

	await sighting(directory, id('1'), '2026-12-06T08:00:00');
	await writeJson(path.join(directory, 'names.json'), { version: 1, names: { [id('1')]: '412' } });
	await individuals.adopt('cow');
	await individuals.adopt('cow');
	assert.deepEqual(await readdir(directory), ['cow']);
	assert.deepEqual(await individuals.of('cow').nameList(), ['412']);
	assert.equal((await individuals.of('cow').sighting(id('1')))?.name, '412');
});

test('a place goes by what is set on each camera, not by what was kept of it before', () => {
	const robot = { kind: 'milkingRobot', program: null, connected: true, last: null };
	const tally = { left: 10, named: 9 };
	const places = providerPlaces(
		[
			{ name: 'Robot 1', ...robot },
			{ name: 'Robot 2', ...robot }
		],
		{
			barn: { exits: { agrigate: { 'Robot 1': [0.4, 0.5], 'Robot 2': 'auto' } } },
			yard: { exits: { agrigate: { 'Robot 2': 'auto', Gone: 'auto' } } }
		},
		{
			barn: { 'Robot 2': found([0.6, 0.3]) },
			yard: { 'Robot 1': found([0.5, 0.5]), 'Robot 2': found(null, 4) }
		},
		{ barn: { 'Robot 1': tally }, yard: { 'Robot 1': tally } }
	);
	const looking = { exit: null, marked: false, tally: null };
	assert.deepEqual(places, [
		{
			name: 'Robot 1',
			...robot,
			cameras: { barn: { exit: [0.4, 0.5], marked: true, counted: 0, tally } }
		},
		{
			name: 'Robot 2',
			...robot,
			cameras: {
				barn: { exit: [0.6, 0.3], marked: false, counted: 0, tally: null },
				yard: { ...looking, counted: 4 }
			}
		},
		// One the provider no longer knows is listed as long as it is set.
		{
			name: 'Gone',
			kind: null,
			program: null,
			connected: false,
			last: null,
			cameras: { yard: { ...looking, counted: 0 } }
		}
	]);
});

test('it is said on which pictures alerts only suggest names', async (t) => {
	const { directory, folder } = await individualsFolder(t);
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
