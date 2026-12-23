<script lang="ts">
	import { page } from '$app/state';
	import { getConnections } from '$lib/remote/ai-connections.remote';
	import AiConnectionEditor from '$lib/components/ai-connection-editor.svelte';
	import PageHeader from '$lib/components/page-header.svelte';
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	const id = $derived(page.url.searchParams.get('id'));
	const connections = await getConnections();
	const initial = $derived(connections.find((connection) => connection.id === id));
	const back = { href: resolve('/validator'), label: 'AI check' };
</script>

<section class="page-narrow">
	{#if id && !initial}
		<PageHeader {back} title="Connection not found" description="It may have been removed." />
	{:else}
		<PageHeader
			{back}
			title={initial ? initial.name : 'Connect AI check'}
			description="Connect Google Gemini to check detections before alerts are sent."
		/>
		{#key id}
			<AiConnectionEditor
				{initial}
				onSaved={() => goto(resolve('/validator'))}
				onCancel={() => void goto(resolve('/validator'))}
			/>
		{/key}
	{/if}
</section>
