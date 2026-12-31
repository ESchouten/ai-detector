import { isDeepStrictEqual } from 'node:util';

// Settings laid over others: the file of a mode over that of its preset, and what a person changed
// over what a preset gives.

export type Settings = Record<string, unknown>;

export const isSettings = (value: unknown): value is Settings =>
	typeof value === 'object' && value !== null && !Array.isArray(value);

/** The settings with others laid over them, which need to hold only what they change. */
export const laidOver = (settings: Settings, over: Settings): Settings => ({
	...settings,
	...Object.fromEntries(
		Object.entries(over).map(([key, value]) => {
			const own = settings[key];
			return [key, isSettings(own) && isSettings(value) ? laidOver(own, value) : value];
		})
	)
});

/** What was given for each setting that a person changed since; null where nothing was. */
export function originals(given: Settings, own: Settings): Settings {
	const keys = new Set([...Object.keys(given), ...Object.keys(own)]);
	return Object.fromEntries(
		[...keys]
			.filter((key) => !isDeepStrictEqual(given[key], own[key]))
			.map((key) => {
				const [before, now] = [given[key], own[key]];
				return [
					key,
					isSettings(before) && isSettings(now) ? originals(before, now) : (before ?? null)
				];
			})
	);
}

/** The settings as they were given, from what a person made of them and the `originals`. */
export function asGiven(own: Settings, original: Settings): Settings {
	const given = { ...own };
	for (const [key, value] of Object.entries(original)) {
		const now = own[key];
		if (value === null) delete given[key];
		else given[key] = isSettings(now) && isSettings(value) ? asGiven(now, value) : value;
	}
	return given;
}

/**
 * Newer settings with what a person had changed of the ones `given` before. A change within
 * settings that are no longer there goes with them.
 */
export function withChanges(newer: unknown, given: unknown, own: unknown): unknown {
	if (isDeepStrictEqual(own, given)) return newer;
	if (!isSettings(own) || !isSettings(given)) return own;
	if (!isSettings(newer)) return newer;
	return Object.fromEntries(
		[...new Set([...Object.keys(newer), ...Object.keys(own)])]
			.map((key) => [key, withChanges(newer[key], given[key], own[key])])
			.filter(([, value]) => value !== undefined)
	);
}

/** Settings without these names, as a key or in a list. */
export function withoutNames(settings: unknown, names: string[]): unknown {
	if (Array.isArray(settings))
		return settings
			.filter((item) => !names.includes(item))
			.map((item) => withoutNames(item, names));
	if (!isSettings(settings)) return settings;
	return Object.fromEntries(
		Object.entries(settings)
			.filter(([key]) => !names.includes(key))
			.map(([key, value]) => [key, withoutNames(value, names)])
	);
}
