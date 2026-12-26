<script lang="ts">
	import { resolve } from '$app/paths';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import { Checkbox } from '#lib/components/ui/checkbox/index.ts';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import { Plus, SquareDashed } from '@lucide/svelte';
	import CameraPicture from './camera-picture.svelte';
	import AreaOutline from './area-outline.svelte';
	import DetectionArea from './detection-area.svelte';
	import { plural } from '#lib/format.ts';
	import { withArea } from '#lib/detector-editor.ts';
	import type { Watched } from '#lib/schema.ts';
	type Choice = { id: string; name: string };
	let {
		cameras,
		watched = $bindable(),
		disabled
	}: {
		cameras: Choice[];
		/** The selected cameras, each with the area it is watched in if that is a part. */
		watched: Watched;
		disabled: boolean;
	} = $props();
	const selected = $derived(cameras.filter(({ id }) => id in watched));
	const all = $derived(selected.length === cameras.length);
	let editing = $state<Choice>();
	function select(chosen: Choice[]) {
		watched = Object.fromEntries(chosen.map(({ id }) => [id, watched[id] ?? {}]));
	}
</script>

{#if cameras.length}
	<Field.Set>
		<div class="flex flex-wrap items-end justify-between gap-3">
			<div class="flex flex-col gap-1.5">
				<Field.Legend class="mb-0">Which cameras should it watch?</Field.Legend>
				<Field.Description>A camera can be watched by several detectors.</Field.Description>
			</div>
			{#if cameras.length > 1}
				<Button variant="outline" size="sm" {disabled} onclick={() => select(all ? [] : cameras)}>
					{all ? 'Clear selection' : 'Select all cameras'}
				</Button>
			{/if}
		</div>
		<div class="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
			{#each cameras as camera (camera.id)}
				{const checked = $derived(camera.id in watched)}
				{const area = $derived(watched[camera.id]?.area)}
				<div
					class={[
						'relative rounded-xl outline-2 outline-offset-2 transition-[outline-color]',
						checked ? 'outline-primary' : 'outline-transparent'
					]}
				>
					<CameraPicture id={camera.id} label={camera.name}>
						{#snippet overlay(size)}
							{#if area}<AreaOutline {area} {size} />{/if}
						{/snippet}
						{#snippet caption()}
							<p class="min-w-0 truncate pl-8 text-sm font-medium">{camera.name}</p>
						{/snippet}
					</CameraPicture>
					<label
						for={`detector-camera-${camera.id}`}
						class="absolute inset-0 z-10 flex cursor-pointer items-end rounded-xl p-3 has-disabled:cursor-default"
					>
						<Checkbox
							id={`detector-camera-${camera.id}`}
							{checked}
							class="size-5 border-white/70 bg-black/40"
							onCheckedChange={(value) => {
								select(cameras.filter(({ id }) => (id === camera.id ? value : id in watched)));
							}}
							{disabled}
						/>
						<span class="sr-only">{camera.name}</span>
					</label>
					{#if checked}
						<Button
							variant="secondary"
							size="sm"
							class="absolute top-2 right-2 z-20"
							{disabled}
							onclick={() => (editing = camera)}
						>
							<SquareDashed data-icon="inline-start" aria-hidden="true" />
							{area ? 'Part of the picture' : 'Whole picture'}
							<span class="sr-only">· {camera.name}</span>
						</Button>
					{/if}
				</div>
			{/each}
		</div>
		<p role="status" class="text-sm text-muted-foreground">
			{selected.length
				? plural(selected.length, ['# camera selected', '# cameras selected'])
				: 'Choose at least one camera to continue.'}
		</p>
	</Field.Set>
{:else}
	<Alert.Root>
		<Alert.Title>Add a camera first</Alert.Title>
		<Alert.Description>
			A detector watches cameras you have connected.

			<Button href={resolve('streams/add')} variant="outline" size="sm" class="mt-2">
				<Plus data-icon="inline-start" aria-hidden="true" />Add cameras
			</Button>
		</Alert.Description>
	</Alert.Root>
{/if}

<Dialog.Root
	open={!!editing}
	onOpenChange={(open) => {
		if (!open) editing = undefined;
	}}
>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-3xl">
		{#if editing}
			{const camera = $derived(editing)}
			<DetectionArea
				{camera}
				area={watched[camera.id].area ?? []}
				onDone={(area) => {
					watched = withArea(watched, camera.id, area);
					editing = undefined;
				}}
			/>
		{/if}
	</Dialog.Content>
</Dialog.Root>
