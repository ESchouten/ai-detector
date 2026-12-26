import { createHash } from 'node:crypto';
import { stat } from 'node:fs/promises';
import path from 'node:path';
import * as v from 'valibot';
import type { DetectorConfig, IdentityPreset } from '../../schema.ts';
import { UserError } from '../../user-error.ts';
import { webLog } from '../web-log.ts';
import { completePresets } from './preset-files.ts';

const folderListing = v.array(v.object({ name: v.string(), download_url: v.nullable(v.string()) }));

async function fetchJson(url: string, signal: AbortSignal): Promise<unknown> {
	const response = await fetch(url, {
		signal,
		headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'ai-detector' }
	});
	if (!response.ok)
		throw new Error(/* @wc-ignore */ `${new URL(url).host} answered ${response.status}`);
	return response.json();
}

/**
 * The presets published for every installation, from a folder listing in GitHub's format.
 * A preset this version of the application cannot use is left out, so that an older
 * installation keeps what it has.
 */
export async function publishedPresets<T>(
	url: string,
	read: (file: string, input: unknown) => T,
	signal: AbortSignal
): Promise<T[]> {
	const files = v.parse(folderListing, await fetchJson(url, signal));
	const fetched = await Promise.all(
		files.map(async ({ name, download_url }) =>
			name.endsWith('.json') && download_url ? [[name, await fetchJson(download_url, signal)]] : []
		)
	);
	return completePresets(Object.fromEntries(fetched.flat())).flatMap(([name, input]) => {
		try {
			return [read(name, input)];
		} catch (error) {
			if (!(error instanceof UserError)) throw error;
			webLog.warn(`Skipped a published preset this version cannot use. ${error.message}`);
			return [];
		}
	});
}

/** The presets to choose from: a published preset replaces the bundled one of the same name. */
export function withPublished<T extends { id: string }>(bundled: T[], published: T[]): T[] {
	return [
		...published,
		...bundled.filter(({ id }) => !published.some((preset) => preset.id === id))
	].sort((a, b) => a.id.localeCompare(b.id, 'en'));
}

/** The models a detector names. */
export function detectorModels(detector: DetectorConfig | undefined): string[] {
	return [detector?.yolo?.model, detector?.dino?.model].filter((item) => typeof item === 'string');
}

/** The models that following a kind of individual names, with those of the detector it brings. */
export function identityModels({
	individuals,
	detector
}: Pick<IdentityPreset, 'individuals' | 'detector'>): string[] {
	const models = [
		individuals.model,
		individuals.pictures.model,
		...Object.values(individuals.readers ?? {}).flatMap(({ finder, reader }) => [finder, reader])
	];
	return [...models.filter((item) => typeof item === 'string'), ...detectorModels(detector)];
}

/** The folder in `models/` where the detector keeps a model it downloaded, as `model_assets.py` names it. */
export function modelFolder(model: string): string {
	return createHash('sha256').update(model).digest('hex').slice(0, 16);
}

/**
 * Whether all these models can be downloaded now (or are already cached under `directory`).
 * Detectors move to a preset only then: a model that cannot be fetched would stop their
 * monitoring. A model named without an address is fetched by the detector's own library and is
 * not checked.
 */
export async function modelsAvailable(
	models: string[],
	signal: AbortSignal,
	directory: string
): Promise<boolean> {
	return (await Promise.all(models.map((item) => downloadable(item, signal, directory)))).every(
		Boolean
	);
}

/** Whether a model can be downloaded now; one that is a file, or already cached, always can. */
async function downloadable(
	model: string,
	signal: AbortSignal,
	directory: string
): Promise<boolean> {
	if (!/^https?:\/\//i.test(model)) return true;
	try {
		const name = path.posix.basename(new URL(model).pathname);
		if ((await stat(path.join(directory, 'models', modelFolder(model), name))).isFile())
			return true;
	} catch {
		// Fall back to the network probe when no local cached file is present.
	}
	try {
		const response = await fetch(model, { signal, headers: { Range: 'bytes=0-0' } });
		await response.body?.cancel();
		return response.ok;
	} catch {
		signal.throwIfAborted();
		return false;
	}
}
