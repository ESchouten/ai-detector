import { command, query } from '$app/server';
import * as v from 'valibot';
import { ConfigurationError } from '#lib/configuration.ts';
import { KINDS } from '#lib/kinds/index.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import {
	readIdentities,
	readPresets,
	requireModels,
	validPresets
} from '#lib/server/configuration/presets.ts';
import { configurationAction } from '#lib/server/configuration/request.ts';
import { camerasDetecting, camerasRecognising } from '#lib/server/configuration/tasks.ts';

/** The preset of a task, unless this installation has none of that name. */
async function presetOf({ preset, identity }: { preset: string; identity?: boolean }) {
	const presets = identity
		? (await validPresets(readIdentities)).filter(({ detector }) => detector)
		: await validPresets(readPresets);
	return presets.find(({ id }) => id === preset);
}

/** What can be done on a camera, and the cameras on which it is done. */
export const getTasks = query(async () => {
	const config = await configuration.read();
	const known = Object.values(KINDS).flatMap((kind) => kind?.tasks() ?? []);
	const offered = await Promise.all(
		known.map(async (task) => {
			const preset = await presetOf(task);
			if (!preset) return [];
			const cameras =
				'kind' in preset
					? camerasRecognising(config, preset.kind)
					: camerasDetecting(config, preset.id);
			return [{ ...task, cameras }];
		})
	);
	return offered.flat();
});

export const saveTasks = command(
	v.array(
		v.object({
			preset: v.string(),
			identity: v.optional(v.boolean(), false),
			cameras: v.array(v.string())
		})
	),
	(tasks) =>
		configurationAction(async () => {
			const config = await configuration.read();
			const chosen = await Promise.all(
				tasks.map(async ({ cameras, ...task }) => {
					const preset = await presetOf(task);
					if (!preset)
						throw new ConfigurationError(
							'This preset is no longer available. Choose another preset.'
						);
					if ('kind' in preset && cameras.length && !camerasRecognising(config, preset.kind).length)
						await requireModels(preset);
					return { preset, cameras };
				})
			);
			await configuration.saveTasks(chosen);
		})
);
