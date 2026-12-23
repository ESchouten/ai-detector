<script lang="ts">
	import { fromAction } from 'svelte/attachments';
	import { enhance } from '$app/forms';
	import { resolve } from '$app/paths';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { Progress } from '#lib/components/ui/progress/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import PageHeader from '#lib/components/page-header.svelte';
	import { calendarDate, calendarDay, dataSize, plural } from '#lib/format.ts';
	import { getIdentityStorage } from '#lib/remote/identities.remote.ts';
	let { data, form } = $props();
	const used = $derived(data.space.total - data.space.available);
	const identityStorage = getIdentityStorage();
</script>

<section class="page-narrow">
	<PageHeader
		back={{ href: resolve('settings'), label: 'Settings' }}
		title="Storage"
		description="Recordings are kept until you remove them. Nothing is deleted automatically."
	/>

	<div class="panel flex flex-col gap-3 p-5">
		<div class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
			<p class="text-lg font-semibold tabular-nums">{dataSize(data.space.available)} free</p>
			<p class="text-sm text-muted-foreground tabular-nums">
				{dataSize(used)} used of {dataSize(data.space.total)}
			</p>
		</div>
		<Progress
			value={data.space.total ? (100 * used) / data.space.total : 0}
			aria-label="Storage used"
			class={data.space.low ? '[&>div]:bg-status-bad' : ''}
		/>
	</div>
	{#if data.space.low}
		<Alert.Root variant="destructive">
			<Alert.Title>Storage is almost full</Alert.Title>
			<Alert.Description>Free some space so new recordings can be saved.</Alert.Description>
		</Alert.Root>
	{/if}

	{#if form?.message}
		<p role="status" class="text-sm font-medium">{form.message}</p>
	{/if}

	<section class="flex flex-col gap-4" aria-labelledby="storage-cleanup">
		<div class="flex flex-col gap-1">
			<h2 id="storage-cleanup" class="text-base font-semibold">Remove old recordings</h2>
			<p class="text-sm text-muted-foreground">
				Choose a date to see how many recordings would be removed. Export the ones you want to keep
				first from
				<a
					href={resolve('detections')}
					class="font-medium text-foreground underline underline-offset-4"
				>
					Recordings
				</a>.
			</p>
		</div>
		<form
			method="POST"
			action="?/preview"
			{@attach fromAction(enhance)}
			class="flex flex-wrap items-end gap-3"
		>
			<Field.Field class="w-auto">
				<Field.Label for="before-date">Recordings before</Field.Label>
				<Input id="before-date" name="before" type="date" max={calendarDay(new Date())} required />
			</Field.Field>
			<Button type="submit" variant="outline">Review</Button>
		</form>
		{#if form?.revision}
			<div class="panel flex flex-col items-start gap-3 p-4">
				<p class="text-sm font-medium">
					{plural(form.count ?? 0, [
						`# recording before ${calendarDate(form.before)}`,
						`# recordings before ${calendarDate(form.before)}`
					])}
				</p>
				<p class="text-sm text-muted-foreground">
					{form.count
						? 'Removing them cannot be undone. Settings and newer recordings are kept.'
						: 'There is nothing to remove before this date.'}
				</p>
				{#if form.count}
					<form method="POST" action="?/remove" {@attach fromAction(enhance)}>
						<input type="hidden" name="before" value={form.before} />
						<input type="hidden" name="revision" value={form.revision} />
						<Button type="submit" variant="destructive">
							{plural(form.count, ['Remove # recording', 'Remove # recordings'])}
						</Button>
					</form>
				{/if}
			</div>
		{/if}
	</section>

	<section class="flex flex-col gap-4 border-t pt-6" aria-labelledby="storage-cache">
		<div class="flex flex-col gap-1">
			<h2 id="storage-cache" class="text-base font-semibold">Model cache</h2>
			<p class="text-sm text-muted-foreground">
				Prepared models and unused downloads. Pause monitoring before clearing them; the next start
				prepares models again, which can take several minutes on NVIDIA hardware.
			</p>
		</div>
		<form method="POST" action="?/cache" {@attach fromAction(enhance)}>
			<Button type="submit" variant="outline">Clear model cache</Button>
		</form>
	</section>

	{#if identityStorage.error}
		<!-- Leave core disk space and cleanup controls usable if identity sizing fails. -->
	{:else if !identityStorage.ready}
		<p class="border-t pt-6 text-sm text-muted-foreground">Checking identity storage…</p>
	{:else}
		{const usage = $derived(identityStorage.current)}
		{#if usage}
			<section class="flex flex-col gap-2 border-t pt-6" aria-labelledby="storage-identities">
				<h2 id="storage-identities" class="text-base font-semibold">Identities</h2>
				<p class="flex flex-wrap gap-x-1.5 text-sm tabular-nums">
					<span class="font-medium">{dataSize(usage.bytes)}</span>
					<span aria-hidden="true" class="text-muted-foreground">·</span>
					<span class="text-muted-foreground">
						{plural(usage.named, ['# named sighting', '# named sightings'])}
					</span>
					{#if usage.other}
						<span aria-hidden="true" class="text-muted-foreground">·</span>
						<span class="text-muted-foreground">
							{plural(usage.other, ['# unnamed', '# unnamed'])}
						</span>
					{/if}
				</p>
				<p class="text-sm text-muted-foreground">
					Named sightings stay until you delete them on
					<a
						href={resolve('identities')}
						class="font-medium text-foreground underline underline-offset-4"
					>
						Identities
					</a>. Unnamed ones are kept only while live or used by a saved recording.
				</p>
			</section>
		{/if}
	{/if}
</section>
