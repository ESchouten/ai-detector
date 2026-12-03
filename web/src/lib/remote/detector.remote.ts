import { error } from '@sveltejs/kit';
import { configurationAction } from '$lib/server/configuration/request';
import { command, query } from '$app/server';
import * as v from 'valibot';
import { configuration } from '$lib/server/configuration';
import { detectorInput } from '$lib/configuration';
import { detectorMeta } from '$lib/schema';
import { identityDetector } from '$lib/server/configuration/followed-presets';
import { readPresets, readPresetsForSaving } from '$lib/server/configuration/presets';
import { presetFile, readPresetChoices } from '$lib/server/configuration/preset-files';

export const getDetectorPresets = query(() => readPresetChoices(readPresets));

export const getDetectorPreset = query(
	v.object({ id: v.string(), mode: v.string() }),
	({ id, mode }) =>
		configurationAction(async () => {
			const file = presetFile(id, mode);
			const preset = (await readPresets()).find((preset) => preset.id === file);
			if (!preset) error(404, 'This preset is no longer available. Choose another preset.');
			return structuredClone(preset.detector);
		})
);

/** For navigation; unreadable settings are reported by the page that needs them. */
export const getDetectorCount = query(async () => {
	try {
		return (await configuration.read()).config.detectors.length;
	} catch {
		return 0;
	}
});

/** The saved detectors; `identity` marks the one the followed identity preset brought. */
export const getDetectors = query(async () => {
	const document = await configuration.read();
	const { config, app } = document;
	const identity = identityDetector(document);
	return config.detectors.map((detector, index) => ({
		detector,
		meta: app.detectors[index],
		identity: index === identity
	}));
});

export const saveDetector = command(detectorInput, (input) =>
	configurationAction(async () => configuration.saveDetector(input, await readPresetsForSaving()))
);
export const deleteDetector = command(detectorMeta, ({ label }) =>
	configurationAction(() => configuration.deleteDetector(label))
);
