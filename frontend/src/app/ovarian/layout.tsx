import { Navbar } from "@/components/layout/navbar"
import { FooterSection } from "@/components/layout/sections/footer"
import type { Metadata } from "next"
import { site } from "@/config/site"

const title = "Ovarian Tumor Classification"
const description = "Provide the 12 selected clinical predictors below to generate a model-based classification."

export const metadata: Metadata = {
    title,
    description,
    keywords: [
        "ovarian cancer",
        "cancer prediction",
        "machine learning",
        "biomarkers",
        "health prediction",
        "medical AI"
    ],
    openGraph: {
        type: "website",
        url: `${site.url}/predict`,
        title: `${title} | ${site.name}`,
        description,
        images: [
            {
                url: site.ogImage,
                width: 1200,
                height: 630,
                alt: title
            }
        ]
    },
    twitter: {
        card: "summary_large_image",
        title: `${title} | ${site.name}`,
        description,
        images: [site.ogImage]
    }
}

export default function PredictLayout({
    children
}: {
    children: React.ReactNode
}) {
    return (
        <>
            <Navbar />
            {children}
            <FooterSection />
        </>
    )
}

