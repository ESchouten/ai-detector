<script lang="ts">
	import { resolve } from '$app/paths';
	import { Download } from '@lucide/svelte';
	import * as v from 'valibot';
	import { SvelteURLSearchParams } from 'svelte/reactivity';
	import { Button, buttonVariants } from '#lib/components/ui/button/index.ts';
	import { Checkbox } from '#lib/components/ui/checkbox/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import { recordingExportInput, stageLabel } from '#lib/detections.ts';
	import { plural } from '#lib/format.ts';
	import { getExportCount } from '#lib/remote/detections.remote.ts';
	import type { Stage } from '#lib/schema.ts';

	let {
		type,
		category,
		stage,
		individual,
		kind
	}: {
		type?: string;
		/** What people read for `type`. */
		category?: string;
		stage?: Stage;
		individual?: string;
		kind?: string;
	} = $props();
	let open = $state(false);
	let from = $state('');
	let to = $state('');
	let photosOnly = $state(false);
	const selection = $derived(
		v.safeParse(recordingExportInput, {
			type,
			stage,
			individual,
			kind,
			from: from || undefined,
			to: to || undefined
		})
	);
	const count = $derived(open && selection.success ? getExportCount(selection.output) : null);
	const search = $derived.by(() => {
		const params = new SvelteURLSearchParams();
		const content = photosOnly ? 'photos' : '';
		for (const [key, value] of Object.entries({
			type,
			stage,
			individual,
			kind,
			from,
			to,
			content
		})) {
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
			<Dialog.Title>Export recordings</Dialog.Title>
			<Dialog.Description>
				Download images, videos and detection details in one ZIP to share for model improvement.
			</Dialog.Description>
		</Dialog.Header>
		<p class="text-sm">
			{category ?? 'All categories'} · {stage ? stageLabel(stage) : 'All results'}
			{#if individual}
				<span aria-hidden="true">·</span> {individual}
			{/if}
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
			<Field.Description id="export-dates-help">
				Optional. Leave both empty to include all dates.
			</Field.Description>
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
			{const total = $derived(count.current)}
			{#if count.error}
				<p role="alert" class="text-sm text-danger-foreground">
					Could not read the recordings. Close this window and try again.
				</p>
			{:else if total === undefined}
				<p role="status" class="text-sm text-muted-foreground">Counting recordings…</p>
			{:else}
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
						href={resolve(`detections/export?${search}`)}
						download
						data-sveltekit-reload
						disabled={!total}
					>
						<Download data-icon="inline-start" aria-hidden="true" />Download ZIP
					</Button>
				</Dialog.Footer>
			{/if}
		{/if}
	</Dialog.Content>
</Dialog.Root>
