<script lang="ts">
	import { page } from '$app/state';
	import * as Sidebar from '#lib/components/ui/sidebar/index.js';
	import type { WithoutChildren } from '#lib/utils.ts';
	import type { ComponentProps } from 'svelte';
	import { isActive, type NavItem } from '#lib/navigation.ts';

	let {
		items,
		...restProps
	}: {
		items: NavItem[];
	} & WithoutChildren<ComponentProps<typeof Sidebar.Group>> = $props();
</script>

<Sidebar.Group {...restProps}>
	<Sidebar.Menu>
		{#each items as item (item.href)}
			{const active = $derived(isActive(item, page.url.pathname))}
			{const external = $derived(item.href.startsWith('http'))}
			<Sidebar.MenuItem>
				<Sidebar.MenuButton isActive={active} class="h-9 gap-2.5 px-2.5">
					{#snippet child({ props })}
						<a
							href={item.href}
							{...props}
							aria-current={active ? 'page' : undefined}
							target={external ? '_blank' : undefined}
							rel={external ? 'noreferrer' : undefined}
						>
							<item.icon />
							<span>{item.title}</span>
						</a>
					{/snippet}
				</Sidebar.MenuButton>
			</Sidebar.MenuItem>
		{/each}
	</Sidebar.Menu>
</Sidebar.Group>
