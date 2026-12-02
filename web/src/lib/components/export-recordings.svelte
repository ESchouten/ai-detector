<script lang="ts">
	import { resolve } from '$app/paths';
	import { Download } from '@lucide/svelte';
	import * as v from 'valibot';
	import { SvelteURLSearchParams } from 'svelte/reactivity';
	import { Button, buttonVariants } from '$lib/components/ui/button';
	import { Checkbox } from '$lib/components/ui/checkbox';
	import { Input } from '$lib/components/ui/input';
	import * as Dialog from '$lib/components/ui/dialog';
	import * as Field from '$lib/components/ui/field';
	import * as Tabs from '$lib/components/ui/tabs';
	import { categoryName, recordingExportInput, stageLabel } from '$lib/detections';
	import { plural } from '$lib/format';
	import { getExportCount } from '$lib/remote/detections.remote';
	import { getIdentityExportCount } from '$lib/remote/identities.remote';
	import type { Stage } from '$lib/schema';

	let { type, stage }: { type?: string; stage?: Stage } = $props();
	let open = $state(false);
	let from = $state('');
	let to = $state('');
	let photosOnly = $state(false);
	// The pictures of named identities are exported from here too, where individuals are followed.
	let content = $state<'recordings' | 'identities'>('recordings');
	const pictures = $derived(open ? getIdentityExportCount() : null);
	const selection = $derived(
		v.safeParse(recordingExportInput, { type, stage, from: from || undefined, to: to || undefined })
	);
	const count = $derived(open && selection.success ? getExportCount(selection.output) : null);
	const search = $derived.by(() => {
		const params = new SvelteURLSearchParams();
		const content = photosOnly ? 'photos' : '';
		for (const [key, value] of Object.entries({ type, stage, from, to, content })) {
			if (value) params.set(key, value);
		}
		return params.toString();
	});
</script>

<Dialog.Root bind:open>
	<Dialog.Trigger class={buttonVariants({ variant: 'outline' })}>
		<Download data-icon="inline-start" aria-hidden="true" />Export
	</Dialog.Trigger>
	<Dialog.Content>
		<Dialog.Header>
			{#if content === 'identities'}
				<Dialog.Title>Export identities</Dialog.Title>
				<Dialog.Description>
					Download the pictures of every named identity in one ZIP to share for model improvement.
					Names and numbers stay here: each identity gets a code.
				</Dialog.Description>
			{:else}
				<Dialog.Title>Export recordings</Dialog.Title>
				<Dialog.Description>
					Download images, videos and detection details in one ZIP to share for model improvement.
				</Dialog.Description>
			{/if}
		</Dialog.Header>
		{#await pictures then counted}
			{#if counted !== null}
				<Tabs.Root bind:value={content}>
					<Tabs.List>
						<Tabs.Trigger value="recordings">Recordings</Tabs.Trigger>
						<Tabs.Trigger value="identities">Identities</Tabs.Trigger>
					</Tabs.List>
				</Tabs.Root>
			{/if}
		{/await}
		{#if content === 'identities'}
			{#await pictures then counted}
				<p role="status" class="text-sm text-muted-foreground">
					{counted
						? plural(counted, ['# picture selected.', '# pictures selected.'])
						: 'No identities named yet.'}
				</p>
				<Dialog.Footer>
					<Button
						href={resolve('/identities/export')}
						download
						data-sveltekit-reload
						disabled={!counted}
					>
						<Download data-icon="inline-start" aria-hidden="true" />Download ZIP
					</Button>
				</Dialog.Footer>
			{/await}
		{:else}
			<p class="text-sm">
				{type ? categoryName(type) : 'All categories'} · {stage ? stageLabel(stage) : 'All results'}
			</p>
			<Field.Group>
				<Field.Group class="sm:flex-row">
					<Field.Field data-invalid={!selection.success || undefined}>
						<Field.Label for="export-from">From date</Field.Label>
						<Input
							id="export-from"
							type="date"
							bind:value={from}
							max={to || undefined}
							aria-invalid={!selection.success}
							aria-describedby={selection.success ? 'export-dates-help' : 'export-dates-error'}
						/>
					</Field.Field>
					<Field.Field data-invalid={!selection.success || undefined}>
						<Field.Label for="export-to">To date</Field.Label>
						<Input
							id="export-to"
							type="date"
							bind:value={to}
							min={from || undefined}
							aria-invalid={!selection.success}
							aria-describedby={selection.success ? 'export-dates-help' : 'export-dates-error'}
						/>
					</Field.Field>
				</Field.Group>
				<Field.Description id="export-dates-help"
					>Optional. Leave both empty to include all dates.</Field.Description
				>
				<Field.Field orientation="horizontal">
					<Checkbox id="export-photos" bind:checked={photosOnly} />
					<Field.Content>
						<Field.Label for="export-photos">Only the original photos</Field.Label>
						<Field.Description>
							Leaves out videos and pictures with boxes: a much smaller ZIP to share for model
							improvement.
						</Field.Description>
					</Field.Content>
				</Field.Field>
			</Field.Group>
			{#if !selection.success}
				<p id="export-dates-error" role="alert" class="text-sm text-danger-foreground">
					{selection.issues[0].message}
				</p>
			{:else if count}
				{#await count}
					<p role="status" class="text-sm text-muted-foreground">Counting recordings…</p>
				{:then total}
					<p role="status" class="text-sm text-muted-foreground">
						{total === 0
							? 'No recordings match these filters.'
							: plural(total, [
									'# recording selected, including all pages.',
									'# recordings selected, including all pages.'
								])}
					</p>
					<Dialog.Footer>
						<Button
							href={resolve(`/detections/export?${search}`)}
							download
							data-sveltekit-reload
							disabled={!total}
						>
							<Download data-icon="inline-start" aria-hidden="true" />Download ZIP
						</Button>
					</Dialog.Footer>
				{:catch}
					<p role="alert" class="text-sm text-danger-foreground">
						Could not read the recordings. Close this window and try again.
					</p>
				{/await}
			{/if}
		{/if}
	</Dialog.Content>
</Dialog.Root>
