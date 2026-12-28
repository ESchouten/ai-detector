import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import { presetFromFile } from '../src/lib/server/configuration/preset-files.ts';
import {
	detectorModels,
	downloadModels,
	identityModels,
	modelFolder,
	modelsAvailable,
	publishedPresets,
	withPublished
} from '../src/lib/server/configuration/published-presets.ts';
import { cowIndividuals, detectorOn, readerRules } from './support/configuration.ts';
import { temporaryDirectory } from './support/files.ts';

const folder = 'https://presets.example.test/folder';
const signal = () => AbortSignal.timeout(5000);

/** A stand-in for the published folder: answers by address, and notes what was asked for. */
function publish(t: TestContext, replies: Record<string, unknown>) {
	const asked: { url: string; headers: Record<string, string> }[] = [];
	t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
		asked.push({ url, headers: init.headers as Record<string, string> });
		if (!(url in replies)) return new Response('Not found', { status: 404 });
		return replies[url] instanceof Response ? replies[url] : Response.json(replies[url]);
	});
	return asked;
}

test('published presets come from a folder listing, without what this version cannot use', async (t) => {
	t.mock.method(console, 'warn', () => undefined);
	const asked = publish(t, {
		[folder]: [
			{ name: 'cow-catcher.json', download_url: `${folder}/cow-catcher.json` },
			{ name: 'from-a-later-version.json', download_url: `${folder}/later.json` },
			{ name: 'README.md', download_url: `${folder}/README.md` },
			{ name: 'archive', download_url: null }
		],
		[`${folder}/cow-catcher.json`]: {
			yolo: { model: 'https://models.example.test/cowcatcherV18.pt', confidence: 0.9 },
			exporters: { disk: { directory: 'mounts' } }
		},
		[`${folder}/later.json`]: { yolo: { model: 'next.pt', an_option_of_tomorrow: true } }
	});
	const presets = await publishedPresets(folder, presetFromFile, signal());
	assert.deepEqual(
		presets.map(({ id, name, detector }) => ({ id, name, model: detector.yolo?.model })),
		[
			{
				id: 'cow-catcher',
				name: 'Cow Catcher',
				model: 'https://models.example.test/cowcatcherV18.pt'
			}
		]
	);
	assert.deepEqual(presets[0].detector.cameras, {});
	assert.deepEqual(
		asked.map(({ url }) => url),
		[folder, `${folder}/cow-catcher.json`, `${folder}/later.json`]
	);
});

test('a folder that cannot be read is an error, so that nothing is changed on a guess', async (t) => {
	publish(t, { [`${folder}/empty`]: { message: 'API rate limit exceeded' } });
	await assert.rejects(publishedPresets(folder, presetFromFile, signal()), /answered 404/);
	await assert.rejects(publishedPresets(`${folder}/empty`, presetFromFile, signal()));
});

test('a published preset replaces the bundled one of the same name, and the others stay', () => {
	const preset = (id: string, model: string) => ({
		id,
		name: id,
		detector: detectorOn([], { yolo: { model } })
	});
	assert.deepEqual(
		withPublished(
			[preset('cow-catcher', 'bundled.pt'), preset('general', 'yolo11n.pt')],
			[preset('cow-catcher', 'published.pt'), preset('calving-catcher', 'new.pt')]
		).map(({ id, detector }) => [id, detector.yolo?.model]),
		[
			['calving-catcher', 'new.pt'],
			['cow-catcher', 'published.pt'],
			['general', 'yolo11n.pt']
		]
	);
});

test('models count as available only when every address answers; a bare name is not checked', async (t) => {
	const model = 'https://models.example.test/cowcatcherV18.pt';
	const directory = await temporaryDirectory(t, 'detector-models-');
	const asked = publish(t, { [model]: new Response('weights') });
	const available = (...models: string[]) => modelsAvailable(models, signal(), directory);
	assert.equal(await available(model), true);
	assert.equal(asked[0].headers.Range, 'bytes=0-0');
	assert.equal(await available(model, 'https://models.example.test/gone.pt'), false);
	t.mock.method(globalThis, 'fetch', async () => {
		throw new TypeError('fetch failed');
	});
	assert.equal(await available(model), false);
	assert.equal(await available('yolo11n.pt'), true);
});

test('an identity preset names its own models, those of its readers and those of its detector', () => {
	const base = cowIndividuals({
		model: 'herd.onnx',
		readers: { 'ear-tag': { finder: 'words.pt', reader: 'reader.onnx', ...readerRules } }
	});
	const individuals = { ...base, pictures: { ...base.pictures, model: 'likeness.onnx' } };
	const contains = { model: 'inside.pt', confidence: 0.3, count_min: 2, share_min: 0.15 };
	const detector = detectorOn([], {
		yolo: { model: 'seg.pt', contains },
		dino: { model: 'dino.pt' }
	});
	assert.deepEqual(identityModels({ individuals, detector }), [
		'herd.onnx',
		'likeness.onnx',
		'words.pt',
		'reader.onnx',
		'seg.pt',
		'inside.pt',
		'dino.pt'
	]);
	assert.deepEqual(detectorModels(detector), ['seg.pt', 'inside.pt', 'dino.pt']);
});

test('cached URL models count as available offline without network probes', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-cached-models-');
	const model = 'https://models.example.test/herd.onnx';
	const key = createHash('sha256').update(model).digest('hex').slice(0, 16);
	await mkdir(path.join(directory, 'models', key), { recursive: true });
	await writeFile(path.join(directory, 'models', key, 'herd.onnx'), 'weights');
	const asked = publish(t, {});
	assert.equal(await modelsAvailable([model], signal(), directory), true);
	assert.equal(asked.length, 0);
});

test('new models are downloaded once to where the detector looks, and nothing stays of half of one', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-new-models-');
	const model = 'https://models.example.test/herd.onnx';
	const broken = 'https://models.example.test/broken.onnx';
	const half = new ReadableStream({
		start: (body) => body.enqueue(new TextEncoder().encode('half')),
		pull: (body) => body.error(new TypeError('terminated'))
	});
	const asked = publish(t, { [model]: new Response('weights'), [broken]: new Response(half) });
	const download = (...models: string[]) => downloadModels(models, signal(), directory);
	const kept = (model: string) => path.join(directory, 'models', modelFolder(model));
	assert.equal(await download('yolo11n.pt', model), true);
	assert.equal(await readFile(path.join(kept(model), 'herd.onnx'), 'utf8'), 'weights');
	assert.equal(await download(model), true);
	assert.equal(asked.length, 1);
	assert.equal(await download(model, broken), false);
	assert.deepEqual(await readdir(kept(broken)), []);
	assert.equal(await download('https://models.example.test/gone.onnx'), false);
});
