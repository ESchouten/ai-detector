<script lang="ts">
	import { page } from '$app/state';
	import { readable } from '#lib/facts.ts';
	import { getFacts } from '#lib/remote/identities.remote.ts';

	// What the connected systems know of an individual; nothing when there is none.
	let { kind, name }: { kind: string; name: string } = $props();
	const facts = $derived(
		readable(page.data.kinds?.[kind]?.facts ?? [], getFacts({ kind, name }).current ?? {})
	);
</script>

{#if facts.length}
	<dl class="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 px-4 pb-4 text-sm">
		{#each facts as { name, text } (name)}
			<dt class="text-muted-foreground">{name}</dt>
			<dd>{text}</dd>
		{/each}
	</dl>
{/if}
