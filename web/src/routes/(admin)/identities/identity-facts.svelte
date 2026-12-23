<script lang="ts">
	import { readable } from '$lib/facts';
	import { KINDS } from '$lib/kinds';
	import { getFacts } from '$lib/remote/identities.remote';

	// What the connected systems know of an individual; nothing when there is none.
	let { kind, name }: { kind: string; name: string } = $props();
</script>

{#await getFacts({ kind, name }) then known}
	{@const facts = readable(KINDS[kind]?.facts() ?? [], known)}
	{#if facts.length}
		<dl class="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 px-4 pb-4 text-sm">
			{#each facts as { name, text } (name)}
				<dt class="text-muted-foreground">{name}</dt>
				<dd>{text}</dd>
			{/each}
		</dl>
	{/if}
{/await}
