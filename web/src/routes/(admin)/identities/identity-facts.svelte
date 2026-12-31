<script lang="ts">
	import { readable } from '#lib/facts.ts';
	import { getFacts } from '#lib/remote/identities.remote.ts';

	// What the connected systems know of an individual; nothing when there is none.
	let { kind, name }: { kind: string; name: string } = $props();
	const facts = $derived(getFacts({ kind, name }).current ?? []);
</script>

{#if facts.length}
	<dl class="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 px-4 pb-4 text-sm">
		{#each facts as fact (fact.name)}
			<dt class="text-muted-foreground">{fact.name}</dt>
			<dd>{readable(fact)}</dd>
		{/each}
	</dl>
{/if}
