import { existsSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { dev } from '$app/env';
import { ConfigurationError } from '../../configuration.ts';
import type { DetectorPreset, IdentityPreset } from '../../schema.ts';
import { preview } from '../../version.ts';
import { DATA_DIRECTORY } from '../application-paths.ts';
import { webLog } from '../web-log.ts';
import { newerIdentities, newerPresets } from './followed-presets.ts';
import { configuration } from './index.ts';
import { bundledPresets, identityFromFile, loadPresets } from './preset-files.ts';
import {
	identityAvailable,
	modelAvailable,
	PUBLISHED_PRESETS,
	publishedPresets,
	withPublished
} from './published-presets.ts';

const bundledConfigurations = import.meta.glob('../../../../../config/detector/*.json', {
	eager: true,
	import: 'default'
});
// Identity presets come with the application; none are published between its versions yet.
const bundledIdentities = import.meta.glob('../../../../../config/identity/*.json', {
	eager: true,
	import: 'default'
});
const directory = path.join(DATA_DIRECTORY, 'presets');
const identityDirectory = path.join(directory, 'identity');
/**
 * Where newer presets are published; empty for none. Development and test builds keep the
 * presets they were built with, which may be ahead of the published ones.
 */
const source = process.env.AIDETECTOR_PRESETS_URL ?? (dev || preview ? '' : PUBLISHED_PRESETS);
const DAY = 24 * 60 * 60 * 1000;
/** As last fetched while this application runs. */
let published: DetectorPreset[] = [];

/**
 * This installation's own detector presets replace the bundled and the published ones. A folder
 * that holds only its own identities leaves those in place.
 */
function hasOwnPresets(): boolean {
	return existsSync(directory) && readdirSync(directory).some((name) => name.endsWith('.json'));
}

export async function readPresets(): Promise<DetectorPreset[]> {
	return hasOwnPresets()
		? loadPresets(directory)
		: withPublished(bundledPresets(bundledConfigurations), published);
}

/** The identities to turn on: this installation's own in `presets/identity/`, else the bundled ones. */
export async function readIdentities(): Promise<IdentityPreset[]> {
	return existsSync(identityDirectory)
		? loadPresets(identityDirectory, identityFromFile)
		: bundledPresets(bundledIdentities, identityFromFile);
}

/** These presets, or none while a file of them is invalid. */
export async function validPresets<T>(read: () => Promise<T[]>): Promise<T[]> {
	try {
		return await read();
	} catch (cause) {
		if (!(cause instanceof ConfigurationError)) throw cause;
		return [];
	}
}

/** The presets detectors follow: this installation's own, else the published ones, fetched now. */
async function followedPresets(signal: AbortSignal): Promise<DetectorPreset[]> {
	if (!source || hasOwnPresets()) return readPresets();
	published = await publishedPresets(source, signal);
	return published;
}

/**
 * Detectors that follow a preset take its newest settings, such as a newer model, and identities
 * whose saved settings this version cannot read take those of their preset again. When the
 * published presets cannot be fetched, or the new model cannot be downloaded, they keep the
 * settings they have.
 */
async function updateFollowedPresets(): Promise<void> {
	const signal = AbortSignal.timeout(10_000);
	try {
		if (await configuration.refitIdentity(readIdentities))
			webLog.info(
				'The saved identity settings did not fit this version; identities have the settings of their preset again.'
			);
		const presets = await followedPresets(signal);
		const ready: DetectorPreset[] = [];
		for (const preset of newerPresets(await configuration.read(), presets)) {
			if (await modelAvailable(preset.detector, signal, DATA_DIRECTORY)) ready.push(preset);
			else webLog.warn(`The model of preset "${preset.name}" cannot be downloaded now.`);
		}

		for (const label of await configuration.followPresets(ready))
			webLog.info(`Detector "${label}" now has the current settings of its preset.`);
		for (const identity of newerIdentities(await configuration.read(), await readIdentities()))
			if (!(await identityAvailable(identity, signal, DATA_DIRECTORY)))
				webLog.warn(`The models of identity preset "${identity.name}" cannot be downloaded now.`);
			else if (await configuration.followIdentity(identity))
				webLog.info(`Identities now have the current settings of preset "${identity.name}".`);
	} catch (error) {
		webLog.warn(`Could not check for newer presets: ${(error as Error).message}`, error);
	}
}

/** Refuses an identity preset whose models cannot be had now, which would stop monitoring. */
export async function requireModels(
	preset: Pick<IdentityPreset, 'individuals' | 'detector'>
): Promise<void> {
	if (!(await identityAvailable(preset, AbortSignal.timeout(10_000), DATA_DIRECTORY)))
		throw new ConfigurationError(
			'The models of this preset cannot be downloaded now. Try again later.'
		);
}

/** Before monitoring starts, and once a day while the application runs. */
export async function followPresets(): Promise<void> {
	await updateFollowedPresets();
	setInterval(() => void updateFollowedPresets(), DAY).unref();
}
