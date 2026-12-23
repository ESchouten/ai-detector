<script lang="ts">
	import { readable } from '#lib/facts.ts';
	import { KINDS } from '#lib/kinds/index.ts';
	import { getFacts } from '#lib/remote/identities.remote.ts';

	// What the connected systems know of an individual; nothing when there is none.
	let { kind, name }: { kind: string; name: string } = $props();
	const facts = $derived(
		readable(KINDS[kind]?.facts() ?? [], getFacts({ kind, name }).current ?? {})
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
