import type { RemoteQuery } from '$app/server';
import { onMount } from 'svelte';

/** Asks again every so many seconds while someone looks at the page. */
export function keepFresh(seconds: number, queries: () => RemoteQuery<unknown>[]): void {
	onMount(() => {
		const timer = setInterval(() => {
			if (document.hidden) return;
			// Without an answer the page keeps the last one, until the next time.
			for (const query of queries()) query.refresh().catch(() => undefined);
		}, seconds * 1000);
		return () => clearInterval(timer);
	});
}
