<script lang="ts">
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import DetectorEditor from '#lib/components/detector-editor.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';

	const id = $derived(page.url.searchParams.get('id'));
	const detectors = $derived(await getDetectors());
	const saved = $derived(detectors.find((item) => item.id === id));
	const back = { href: resolve('detectors'), label: 'Detectors' };
	const done = async () => void (await goto(resolve('detectors')));
</script>

<section class="page-narrow">
	{#if id && !saved}
		<PageHeader {back} title="Detector not found" description="It may have been removed." />
	{:else if saved?.identity}
		<PageHeader
			{back}
			title={saved.name}
			description="This detector follows individuals for identities. Its preset and cameras are chosen under Identities."
		>
			{#snippet actions()}
				<Button href={resolve('identities')}>Identities</Button>
			{/snippet}
		</PageHeader>
	{:else}
		<PageHeader {back} title={saved ? saved.name : 'Add a detector'} />

		{#key id}
			<DetectorEditor initial={saved} onDone={done} onCancel={done} />
		{/key}
	{/if}
</section>
