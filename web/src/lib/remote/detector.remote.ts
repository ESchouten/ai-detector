import { error } from '@sveltejs/kit';
import { command, query } from '$app/server';
import * as v from 'valibot';
import { detectorInput, withIds } from '#lib/configuration.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import {
	followedKind,
	presetFile,
	presetVersion
} from '#lib/server/configuration/followed-presets.ts';
import { readPresetChoices } from '#lib/server/configuration/preset-files.ts';
import { readPresets, readPresetsForSaving } from '#lib/server/configuration/presets.ts';
import { configurationAction } from '#lib/server/configuration/request.ts';

export const getDetectorPresets = query(() => readPresetChoices(readPresets));

/** The detector that a preset gives in one of its modes, which follows it from then on. */
export const getDetectorPreset = query(
	v.object({ id: v.string(), mode: v.string() }),
	({ id, mode }) =>
		configurationAction(async () => {
			const file = presetFile({ id, mode });
			const preset = (await readPresets()).find((preset) => preset.id === file);
			if (!preset) error(404, 'This preset is no longer available. Choose another preset.');
			const { detector } = preset;
			return {
				...detector,
				preset: { id, mode: mode || null, version: presetVersion(detector) }
			};
		})
);

/** For navigation; unreadable settings are reported by the page that needs them. */
export const getDetectorCount = query(async () => {
	try {
		return Object.keys((await configuration.read()).detectors).length;
	} catch {
		return 0;
	}
});

/** The saved detectors; `identity` marks one that a followed identity preset brought. */
export const getDetectors = query(async () => {
	const config = await configuration.read();
	return withIds(config.detectors).map((detector) => ({
		...detector,
		identity: !!followedKind(config, detector.id)
	}));
});

export const saveDetector = command(detectorInput, (input) =>
	configurationAction(async () => configuration.saveDetector(input, await readPresetsForSaving()))
);
export const deleteDetector = command(v.string(), (id) =>
	configurationAction(() => configuration.deleteDetector(id))
);
