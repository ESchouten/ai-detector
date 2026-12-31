import { command, query } from '$app/server';
import * as v from 'valibot';
import { wordsFor } from '#lib/kinds.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import {
	readIdentities,
	readPresets,
	requireModels,
	validPresets
} from '#lib/server/configuration/presets.ts';
import { camerasDetecting, camerasRecognising } from '#lib/server/configuration/tasks.ts';
import { knownKinds, knownTasks } from '#lib/server/kinds.ts';
import { UserError } from '#lib/user-error.ts';

/** Of each kind the preset that recognises them, with the detector that follows them. */
async function recognising() {
	const presets = (await validPresets(readIdentities)).filter(({ detector }) => detector);
	return presets.filter(({ kind }, at) => presets.findIndex((other) => other.kind === kind) === at);
}

/**
 * What can be done on a camera, and the cameras on which it is done. Recognising individuals is
 * experimental, so it is only here once a person turned it on in the settings.
 */
export const getTasks = query(async () => {
	const [config, detecting, identities] = await Promise.all([
		configuration.read(),
		validPresets(readPresets),
		recognising()
	]);
	return [
		...knownTasks().flatMap(({ preset, name }) => {
			const offered = detecting.find(({ id }) => id === preset);
			const cameras = camerasDetecting(config, preset);
			return offered ? [{ preset, identity: false, name, about: offered.name, cameras }] : [];
		}),
		...identities
			.filter(({ kind }) => config.individuals[kind])
			.map(({ id, kind }) => {
				const { turnOn, about } = wordsFor(knownKinds(), kind);
				const cameras = camerasRecognising(config, kind);
				return { preset: id, identity: true, name: turnOn, about, cameras };
			})
	];
});

export const saveTasks = command(
	v.array(
		v.object({
			preset: v.string(),
			identity: v.boolean(),
			cameras: v.array(v.string())
		})
	),
	async (tasks) => {
		const config = await configuration.read();
		const named = knownTasks();
		const chosen = await Promise.all(
			tasks.map(async ({ preset: id, identity, cameras }) => {
				const presets = identity ? await recognising() : await validPresets(readPresets);
				const preset = presets.find((offered) => offered.id === id);
				if (!preset)
					throw new UserError('This preset is no longer available. Choose another preset.');
				if ('kind' in preset && cameras.length && !camerasRecognising(config, preset.kind).length)
					await requireModels(preset);
				// The detector is called what was ticked.
				const name = named.find((task) => !identity && task.preset === id)?.name;
				return { preset: { ...preset, name: name ?? preset.name }, cameras };
			})
		);
		await configuration.saveTasks(chosen);
	}
);
