import { existsSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { dev } from '$app/env';
import type { DetectorPreset, IdentityPreset } from '../../schema.ts';
import { preview } from '../../version.ts';
import { UserError } from '../../user-error.ts';
import { DATA_DIRECTORY } from '../application-paths.ts';
import { rememberKinds } from '../kinds.ts';
import { webLog } from '../web-log.ts';
import { newerIdentities, newerPresets } from './followed-presets.ts';
import { configuration } from './index.ts';
import {
	identityFromFile,
	kindFromFile,
	loadPresets,
	presetFromFile,
	presetsFromFiles
} from './preset-files.ts';
import {
	detectorModels,
	downloadModels,
	identityModels,
	modelsAvailable,
	publishedPresets,
	withPublished
} from './published-presets.ts';

const directory = path.join(DATA_DIRECTORY, 'presets');
/**
 * Where newer presets are published; empty for none. Development and test builds keep the
 * presets they were built with, which may be ahead of the published ones.
 */
const source =
	process.env.AIDETECTOR_PRESETS_URL ??
	(dev || preview ? '' : 'https://api.github.com/repos/ESchouten/ai-detector/contents/config');
const DAY = 24 * 60 * 60 * 1000;

/**
 * One folder of `config/`: the presets that came with the application, and the newer ones that
 * are published there. Those in this installation's `own` folder replace both.
 */
function presetFolder<T extends { id: string }>(
	name: string,
	own: string,
	files: Record<string, unknown>,
	fromFile: (file: string, input: unknown) => T
) {
	const bundled = () => presetsFromFiles(files, fromFile);
	/** As last fetched while this application runs. */
	let published: T[] = [];
	const hasOwn = () => existsSync(own) && readdirSync(own).some((file) => file.endsWith('.json'));
	return {
		bundled,
		read: async () => (hasOwn() ? loadPresets(own, fromFile) : withPublished(bundled(), published)),
		async fetch(signal: AbortSignal): Promise<void> {
			if (source && !hasOwn())
				published = await publishedPresets(`${source}/${name}`, fromFile, signal);
		}
	};
}

const kinds = presetFolder(
	'kind',
	path.join(directory, 'kind'),
	import.meta.glob('../../../../../config/kind/*.json', { eager: true, import: 'default' }),
	kindFromFile
);
rememberKinds(kinds.bundled());
const detectors = presetFolder(
	'detector',
	directory,
	import.meta.glob('../../../../../config/detector/*.json', { eager: true, import: 'default' }),
	presetFromFile
);
const identities = presetFolder(
	'identity',
	path.join(directory, 'identity'),
	import.meta.glob('../../../../../config/identity/*.json', { eager: true, import: 'default' }),
	identityFromFile
);

export const readPresets = detectors.read;
/** The identities to turn on. */
export const readIdentities = identities.read;

/** These presets, or none while a file of them is invalid. */
export async function validPresets<T>(read: () => Promise<T[]>): Promise<T[]> {
	try {
		return await read();
	} catch (cause) {
		if (!(cause instanceof UserError)) throw cause;
		return [];
	}
}

/** The presets as they are published now, and what the application knows of each kind with them. */
async function fetchPresets(signal: AbortSignal): Promise<void> {
	await kinds.fetch(signal);
	rememberKinds(await kinds.read());
	await Promise.all([detectors.fetch(signal), identities.fetch(signal)]);
}

/**
 * Detectors that follow a preset take its newest settings, such as a newer model, and identities
 * whose saved settings this version cannot read take those of their preset again. The AI check
 * goes along with the models of this version, unless a person chose others. When the
 * published presets cannot be fetched, or the new model cannot be downloaded, they keep the
 * settings they have.
 */
async function updateFollowedPresets(quit: AbortSignal): Promise<void> {
	try {
		if (await configuration.refitIdentity(readIdentities))
			webLog.info(
				'The saved identity settings did not fit this version; identities have the settings of their preset again.'
			);
		if (await configuration.renewModels())
			webLog.info('The AI check now asks the present models of Google Gemini.');
		await fetchPresets(AbortSignal.timeout(10_000));
		const ready: DetectorPreset[] = [];
		for (const preset of newerPresets(await configuration.read(), await readPresets())) {
			if (await downloadModels(detectorModels(preset.detector), quit, DATA_DIRECTORY))
				ready.push(preset);
			else webLog.warn(`The model of preset "${preset.name}" cannot be downloaded now.`);
		}

		for (const label of await configuration.followPresets(ready))
			webLog.info(`Detector "${label}" now has the current settings of its preset.`);
		const identities = await readIdentities();
		for (const identity of newerIdentities(await configuration.read(), identities))
			if (!(await downloadModels(identityModels(identity), quit, DATA_DIRECTORY)))
				webLog.warn(`The models of identity preset "${identity.name}" cannot be downloaded now.`);
			else if (await configuration.followIdentity(identity, identities))
				webLog.info(`Identities now have the current settings of preset "${identity.name}".`);
	} catch (error) {
		webLog.warn(`Could not check for newer presets: ${(error as Error).message}`, error);
	}
}

/** Refuses an identity preset whose models cannot be had now, which would stop monitoring. */
export async function requireModels(
	preset: Pick<IdentityPreset, 'individuals' | 'detector'>
): Promise<void> {
	if (!(await modelsAvailable(identityModels(preset), AbortSignal.timeout(10_000), DATA_DIRECTORY)))
		throw new UserError('The models of this preset cannot be downloaded now. Try again later.');
}

/** Before monitoring starts, and once a day while the application runs. */
export async function followPresets(): Promise<void> {
	const quit = new AbortController();
	process.once('sveltekit:shutdown', () => quit.abort());
	await updateFollowedPresets(quit.signal);
	setInterval(() => void updateFollowedPresets(quit.signal), DAY).unref();
}
