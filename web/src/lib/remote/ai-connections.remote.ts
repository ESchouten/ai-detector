import { command, query, getRequestEvent } from '$app/server';
import { error } from '@sveltejs/kit';
import * as v from 'valibot';
import { connectionInput, normalizeConnection, withIds } from '#lib/configuration.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { configurationAction } from '#lib/server/configuration/request.ts';
import { detector } from '#lib/server/detector-service.ts';
import { SetupError } from '#lib/server/setup-error.ts';

export const getConnections = query(async () =>
	withIds((await configuration.read()).ai_connections)
);

export const saveConnection = command(connectionInput, (input) =>
	configurationAction(() => configuration.saveConnection(input))
);

export const deleteConnection = command(v.string(), (id) =>
	configurationAction(() => configuration.deleteConnection(id))
);

/** Asks the model about a test picture, to see that it answers. */
export const testConnection = command(v.unknown(), (input) =>
	configurationAction(async () => {
		const { signal } = getRequestEvent().request;
		try {
			await detector.testConnection(normalizeConnection(input), signal);
		} catch (cause) {
			if (cause instanceof SetupError) error(400, cause.message);
			throw cause;
		}
	})
);
