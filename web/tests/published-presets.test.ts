import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import { presetFromFile } from '../src/lib/server/configuration/preset-files.ts';
import {
	identityAvailable,
	modelAvailable,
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

test('a model counts as available only when its address answers; a bare name is not checked', async (t) => {
	const model = 'https://models.example.test/cowcatcherV18.pt';
	const asked = publish(t, { [model]: new Response('weights') });
	const detector = (model: string) => detectorOn([], { yolo: { model } });
	assert.equal(await modelAvailable(detector(model), signal()), true);
	assert.equal(asked[0].headers.Range, 'bytes=0-0');
	assert.equal(
		await modelAvailable(detector('https://models.example.test/gone.pt'), signal()),
		false
	);
	t.mock.method(globalThis, 'fetch', async () => {
		throw new TypeError('fetch failed');
	});
	assert.equal(await modelAvailable(detector(model), signal()), false);
	assert.equal(await modelAvailable(detector('yolo11n.pt'), signal()), true);
});

test('an identity counts as available only when every model it names answers', async (t) => {
	const at = (name: string) => `https://models.example.test/${name}.onnx`;
	const words = 'https://models.example.test/words.pt';
	publish(
		t,
		Object.fromEntries([at('herd'), at('likeness'), words].map((url) => [url, 'weights']))
	);
	const tag = (reader: string) => ({
		finder: words,
		reader,
		...readerRules
	});
	const identity = (reader: string, model = 'yolo26m-seg.pt', likeness = at('likeness')) => {
		const base = cowIndividuals({
			model: at('herd'),
			readers: { 'ear-tag': tag(reader) }
		});
		return {
			individuals: { ...base, pictures: { ...base.pictures, model: likeness } },
			detector: detectorOn([], { yolo: { model } })
		};
	};
	assert.equal(await identityAvailable(identity('reader.onnx'), signal()), true);
	assert.equal(await identityAvailable(identity(at('reader')), signal()), false);
	// The likeness model (`pictures.model`) counts too.
	assert.equal(
		await identityAvailable(
			identity('reader.onnx', 'yolo26m-seg.pt', at('missing-dinov2')),
			signal()
		),
		false
	);
	// The model of the detector it brings counts too.
	assert.equal(await identityAvailable(identity('reader.onnx', at('missing')), signal()), false);
});

test('cached URL models count as available offline without network probes', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-cached-models-');
	const at = (name: string) => `https://models.example.test/${name}.onnx`;
	const cache = async (url: string, content = 'weights') => {
		const key = createHash('sha256').update(url).digest('hex').slice(0, 16);
		const file = path.posix.basename(new URL(url).pathname);
		await mkdir(path.join(directory, 'models', key), { recursive: true });
		await writeFile(path.join(directory, 'models', key, file), content);
	};
	const asked = publish(t, {});
	const base = cowIndividuals({ model: at('herd') });
	const preset = {
		individuals: { ...base, pictures: { ...base.pictures, model: at('likeness') } },
		detector: detectorOn([], { yolo: { model: 'https://models.example.test/seg.pt' } })
	};
	await cache(at('herd'));
	await cache(at('likeness'));
	await cache('https://models.example.test/seg.pt');

	assert.equal(await identityAvailable(preset, signal(), directory), true);
	assert.equal(await modelAvailable(preset.detector, signal(), directory), true);
	assert.equal(asked.length, 0);

	// An empty cached file is ignored and falls back to the network probe.
	await cache(at('likeness'), '');
	assert.equal(await identityAvailable(preset, signal(), directory), false);
	assert.deepEqual(
		asked.map((entry) => entry.url),
		[at('likeness')]
	);
});
