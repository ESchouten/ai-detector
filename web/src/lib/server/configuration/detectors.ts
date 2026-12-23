import type * as v from 'valibot';
import {
	ConfigurationError,
	newId,
	normalizeDetector,
	type detectorInput
} from '../../configuration.ts';
import type { Config, DetectorPreset } from '../../schema.ts';
import { identityDetector, withPresetTelegram } from './followed-presets.ts';

/** `presets` give the Telegram settings of a detector that follows one. */
export function saveDetector(
	config: Config,
	input: v.InferOutput<typeof detectorInput>,
	presets: DetectorPreset[]
): string {
	const detector = normalizeDetector(input.detector);
	const id = input.id ?? newId('detector', config.detectors);
	if (input.id !== undefined) savedDetector(config, id);
	if (
		Object.entries(config.detectors).some(
			([other, { name }]) => other !== id && name === detector.name
		)
	)
		throw new ConfigurationError('A detector with this name already exists.');
	config.detectors[id] = withPresetTelegram(detector, presets);
	return id;
}

export function deleteDetector(config: Config, id: string): void {
	savedDetector(config, id);
	delete config.detectors[id];
}

/** Refuses a detector that is gone, or that is not changed as the others are. */
function savedDetector(config: Config, id: string): void {
	if (!Object.hasOwn(config.detectors, id))
		throw new ConfigurationError('This detector no longer exists.');
	if (id === identityDetector(config))
		throw new ConfigurationError(
			'Identities follow individuals with this detector. Change it under Identities.'
		);
}
