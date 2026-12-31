<script lang="ts">
	import type { Snippet } from 'svelte';
	import { CircleAlert, TriangleAlert } from '@lucide/svelte';

	// Something is wrong that a page shows above all else.
	let {
		tone,
		title,
		detail,
		actions
	}: { tone: 'bad' | 'warn'; title: string; detail: string; actions: Snippet } = $props();
</script>

<div
	role="status"
	class={[
		'flex flex-wrap items-center gap-x-4 gap-y-3 rounded-xl border px-4 py-3',
		tone === 'bad'
			? 'border-danger-foreground/15 bg-danger text-danger-foreground'
			: 'border-warning-foreground/15 bg-warning text-warning-foreground'
	]}
>
	{#if tone === 'bad'}<CircleAlert class="size-5 shrink-0" aria-hidden="true" />
	{:else}<TriangleAlert class="size-5 shrink-0" aria-hidden="true" />{/if}
	<div class="flex min-w-0 flex-1 basis-64 flex-col">
		<p class="text-sm font-semibold break-words">{title}</p>
		<p class="text-sm break-words opacity-90">{detail}</p>
	</div>
	<div class="flex flex-wrap items-center gap-2">
		{@render actions()}
	</div>
</div>
