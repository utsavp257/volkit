import { Masthead } from "@/components/Masthead";
import { Architecture } from "@/components/Architecture";
import { Explorer } from "@/components/Explorer";
import { VolLab } from "@/components/VolLab";
import { Methodology } from "@/components/Methodology";

export default function Home() {
  return (
    <main>
      <Masthead />
      <Architecture />
      <Explorer />
      <VolLab />
      <Methodology />
    </main>
  );
}
