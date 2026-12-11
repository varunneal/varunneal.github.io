import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { SimpleSlug, resolveRelative } from "../util/path"
import { byDateAndAlphabetical } from "./PageList"
import { Date, getDate } from "./Date"
import { i18n } from "../i18n"
import { classNames } from "../util/lang"
import style from "./styles/recentEssays.scss"

interface Options {
  title?: string
  limit?: number
}

const defaultOptions: Required<Options> = {
  title: "Recent Essays",
  limit: 3,
}

export default ((userOpts?: Options) => {
  const opts = { ...defaultOptions, ...userOpts }

  const RecentEssays: QuartzComponent = ({
    allFiles,
    fileData,
    displayClass,
    cfg,
  }: QuartzComponentProps) => {
    if (fileData.slug !== "index") {
      return null
    }

    const essays = allFiles
      .filter(
        (file) =>
          file.slug?.startsWith("essays/") &&
          file.slug !== "essays/index" &&
          !file.frontmatter?.unlisted,
      )
      .sort(byDateAndAlphabetical(cfg))
      .slice(0, opts.limit)

    if (essays.length === 0) {
      return null
    }

    return (
      <div class={classNames(displayClass, "recent-essays")}>
        <h2 class="recent-essays-heading">
          <span>{opts.title}</span>
          <a
            href={resolveRelative(fileData.slug!, "essays/" as SimpleSlug)}
            class="internal see-all"
          >
            see all
            <svg
              aria-hidden="true"
              class="see-all-arrow"
              xmlns="http://www.w3.org/2000/svg"
              viewBox="0 0 1040 600"
            >
              <path
                fill="currentColor"
                d="M60 254H788Q691 173 660 14L748 0Q770 185 980 269V331Q770 415 748 600L660 586Q691 427 788 346H60Z"
              />
            </svg>
          </a>
        </h2>
        <ul class="section-ul">
          {essays.map((page) => {
            const title = page.frontmatter?.title ?? i18n(cfg.locale).propertyDefaults.title

            return (
              <li
                class="section-li"
                data-article-type={
                  page.frontmatter?.type === "technical" ? "technical" : undefined
                }
              >
                <div class="section">
                  <p class="meta">
                    {page.dates && <Date date={getDate(cfg, page)!} locale={cfg.locale} />}
                  </p>
                  <div class="desc">
                    <h3>
                      <a href={resolveRelative(fileData.slug!, page.slug!)} class="internal">
                        {title}
                      </a>
                    </h3>
                  </div>
                </div>
              </li>
            )
          })}
        </ul>
      </div>
    )
  }

  RecentEssays.css = style
  return RecentEssays
}) satisfies QuartzComponentConstructor
