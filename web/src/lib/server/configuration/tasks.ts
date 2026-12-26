import { newId } from '../../configuration.ts';
import { choosePreset, newDetector } from '../../detector-editor.ts';
import type {
	Config,
	DetectorConfig,
	DetectorPreset,
	IdentityPreset,
	Watched
} from '../../schema.ts';
import { savedCamera } from './cameras.ts';
import {
	applyIdentity,
	fromPreset,
	identityDetector,
	turnOffIdentity,
	withPresetTelegram
} from './followed-presets.ts';

/** The detectors that do what a preset is for, by ID. */
function doing({ detectors }: Config, preset: string): [string, DetectorConfig][] {
	return Object.entries(detectors).filter(([, detector]) => detector.preset?.id === preset);
}

/** The cameras on which something is detected as this preset says. */
export function camerasDetecting(config: Config, preset: string): string[] {
	return doing(config, preset).flatMap(([, { cameras }]) => Object.keys(cameras));
}

/** The cameras on which individuals of this kind are recognised by a detector of its preset. */
export function camerasRecognising(config: Config, kind: string): string[] {
	const id = identityDetector(config, kind);
	return id ? Object.keys(config.detectors[id].cameras) : [];
}

/** These cameras, each in the area in which they were `watched` already. */
const watching = (chosen: string[], watched: Watched = {}): Watched =>
	Object.fromEntries(chosen.map((camera) => [camera, watched[camera] ?? {}]));

/**
 * Detects what a preset is for on these cameras and on no others. A detector that is left without
 * cameras goes, and one that is needed for it alerts everyone there is to alert.
 */
export function detectOn(config: Config, preset: DetectorPreset, chosen: string[]): void {
	for (const camera of chosen) savedCamera(config, camera);
	const already = camerasDetecting(config, preset.id);
	const added = chosen.filter((camera) => !already.includes(camera));
	for (const [id, detector] of doing(config, preset.id)) {
		const kept = Object.keys(detector.cameras).filter((camera) => chosen.includes(camera));
		// The first detector takes all that are added.
		detector.cameras = watching([...kept, ...added.splice(0)], detector.cameras);
		if (!Object.keys(detector.cameras).length) delete config.detectors[id];
	}
	if (added.length) addDetector(config, preset, added);
}

function addDetector(
	{ detectors, recipients, alarm, ai_connections }: Config,
	preset: DetectorPreset,
	cameras: string[]
): void {
	const detector = newDetector();
	detector.cameras = watching(cameras);
	detector.exporters.telegram = Object.keys(recipients).map((recipient) => ({ recipient }));
	detector.exporters.alarm = !!alarm;
	const connections = Object.keys(ai_connections);
	const chosen = choosePreset(fromPreset(preset, preset), {
		detector,
		added: true,
		presets: [preset],
		names: Object.values(detectors).map(({ name }) => name),
		suggested: connections.length === 1 ? connections[0] : undefined
	});
	detectors[newId('detector', detectors)] = withPresetTelegram(chosen, [preset]);
}

/** Recognises the individuals that an identity preset is for on these cameras and on no others. */
export function recogniseOn(config: Config, preset: IdentityPreset, chosen: string[]): void {
	for (const camera of chosen) savedCamera(config, camera);
	const id = identityDetector(config, preset.kind);
	if (!id) {
		if (chosen.length) applyIdentity(config, preset, preset, watching(chosen));
	} else if (!chosen.length) turnOffIdentity(config, preset.kind);
	else config.detectors[id].cameras = watching(chosen, config.detectors[id].cameras);
}
