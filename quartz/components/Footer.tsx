import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import style from "./styles/footer.scss"
import { SimpleSlug, resolveRelative } from "../util/path"

interface Options {
  links: Record<string, string>
}

export default ((opts?: Options) => {
  const Footer: QuartzComponent = ({ displayClass, fileData }: QuartzComponentProps) => {
    const links = opts?.links ?? {}
    const linkEntries = Object.entries(links)
    const creditsHref =
      fileData.slug === "404" ? "/credits" : resolveRelative(fileData.slug!, "credits" as SimpleSlug)
    return (
      <footer class={`${displayClass ?? ""}`}>
        {linkEntries.length > 0 && (
          <ul>
            {linkEntries.map(([text, link]) => (
              <li>
                <a href={link}>{text}</a>
              </li>
            ))}
          </ul>
        )}
        <p>
          Varun Neal Srivastava, 2026 <span class="footer-sep">·</span>{" "}
          <a href={creditsHref}>Credits</a>
        </p>
      </footer>
    )
  }

  Footer.css = style
  return Footer
}) satisfies QuartzComponentConstructor
