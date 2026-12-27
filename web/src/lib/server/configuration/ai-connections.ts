import { isDeepStrictEqual } from 'node:util';
import type * as v from 'valibot';
import { askThrough, checked, GEMINI_MODELS } from '../../ai-check.ts';
import { newId, normalizeConnection, type connectionInput } from '../../configuration.ts';
import type { Config } from '../../schema.ts';
import { UserError } from '../../user-error.ts';

/** What `GEMINI_MODELS` was in version 1.0. */
const FORMER_GEMINI_MODELS = [
	'gemini/gemini-3.8-flash',
	'gemini/gemini-3.7-flash',
	'gemini/gemini-3.6-flash',
	'gemini/gemini-3.5-flash',
	'gemini/gemini-3.5-flash-lite',
	'gemini/gemini-3.1-flash-lite'
];

export function saveConnection(
	{ ai_connections, detectors }: Config,
	input: v.InferOutput<typeof connectionInput>
): string {
	const connection = normalizeConnection(input.connection);
	const first = !Object.keys(ai_connections).length;
	const id = input.id ?? newId('connection', ai_connections);
	if (input.id !== undefined && !Object.hasOwn(ai_connections, id))
		throw new UserError('This AI connection no longer exists.');
	if (
		Object.entries(ai_connections).some(
			([other, { name }]) => other !== id && name === connection.name
		)
	)
		throw new UserError('An AI connection with this name already exists.');
	ai_connections[id] = connection;
	// Until there is one, the question that a preset brings waits for it.
	if (first)
		for (const [name, detector] of Object.entries(detectors))
			if (!checked(detector)) detectors[name] = askThrough(detector, id);
	return id;
}

export function deleteConnection({ ai_connections, detectors }: Config, id: string): void {
	if (!Object.hasOwn(ai_connections, id))
		throw new UserError('This AI connection no longer exists.');
	if (Object.values(detectors).some(({ vlm }) => vlm.some(({ connection }) => connection === id)))
		throw new UserError('This connection is in use. Change its detectors before removing it.');
	delete ai_connections[id];
}

/** Gives connections that still have the former models the present ones; says whether any had. */
export function renewModels({ ai_connections }: Config): boolean {
	const former = Object.values(ai_connections).filter(({ model }) =>
		isDeepStrictEqual(model, FORMER_GEMINI_MODELS)
	);
	for (const connection of former) connection.model = GEMINI_MODELS;
	return former.length > 0;
}
