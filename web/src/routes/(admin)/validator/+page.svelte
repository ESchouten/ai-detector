<script lang="ts">
	import { resolve } from '$app/paths';
	import { Plus, Sparkles } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import LinkRows from '#lib/components/link-rows.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { getConnections } from '#lib/remote/ai-connections.remote.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';
	const [connections, detectors] = $derived(await Promise.all([getConnections(), getDetectors()]));
</script>

<section class="page-narrow">
	<PageHeader
		back={{ href: resolve('settings'), label: 'Settings' }}
		title="AI check"
		description="An AI model looks at each clip before an alert is sent and filters out false alarms. Your presets supply the question it answers."
	>
		{#snippet actions()}
			{#if connections.length}
				<Button href={resolve('validator/add')}>
					<Plus data-icon="inline-start" aria-hidden="true" />Add connection
				</Button>
			{/if}
		{/snippet}
	</PageHeader>
	{#if connections.length}
		<LinkRows
			items={connections.map(({ id, name }) => {
				const assigned = detectors.filter(({ vlm }) =>
					vlm.some(({ connection }) => connection === id)
				);
				return {
					title: name,
					href: resolve(`validator/add?id=${id}`),
					icon: Sparkles,
					description: assigned.length
						? `Checks ${assigned.map(({ name }) => name).join(', ')}`
						: 'Not used by a detector yet'
				};
			})}
		/>
		<p class="text-sm text-muted-foreground">
			Turn the AI check on or off for each detector under
			<a
				href={resolve('detectors')}
				class="font-medium text-foreground underline underline-offset-4"
			>
				Detectors
			</a>.
		</p>
	{:else}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><Sparkles aria-hidden="true" /></Empty.Media>
				<Empty.Title>No AI check connected</Empty.Title>
				<Empty.Description>
					Optional. Without it, every detection is recorded and alerted as it is.
				</Empty.Description>
			</Empty.Header>
			<Empty.Content>
				<Button href={resolve('validator/add')}>Connect Google Gemini</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}
</section>
